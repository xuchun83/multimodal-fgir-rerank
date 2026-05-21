# 将tools/top32_results.json中的所有anchor进行重排序，但是全部完成耗时太长，所以还没有形成最终的json文件


import json
import os
import torch
import re
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

def load_qwen25vl_model(base_model_path, lora_adapter_path=None):
    """
    加载 Qwen2.5-VL 模型，并可选择性地应用 LoRA 适配器。
    """
    print("正在加载 Qwen2.5-VL 模型")
    
    try:
        # 加载处理器
        processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
        
        # 配置4-bit量化
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        
        # 加载基础模型
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16, # 使用 torch_dtype 以获得更好性能
            quantization_config=bnb_config,
            trust_remote_code=True,
            device_map="auto"
        )
        
        print(f"模型类型: {base_model.config.model_type}")
        
        # 尝试加载 LoRA 适配器
        if lora_adapter_path and os.path.exists(lora_adapter_path):
            try:
                model = PeftModel.from_pretrained(base_model, lora_adapter_path)
                print("LoRA 适配器加载成功。")
            except Exception as e:
                print(f"警告: LoRA 加载失败，将使用基础模型。错误: {e}")
                model = base_model
        else:
            model = base_model
            print("未提供或未找到 LoRA 路径，使用基础模型。")
            
        return model, processor
        
    except Exception as e:
        print(f"错误: 模型加载失败: {e}")
        return None, None

def compare_candidates(model, processor, anchor_img, candidate_a_img, candidate_b_img):
    """
    让模型比较 candidate_a 和 candidate_b，判断哪一个与 anchor 更相似。
    返回 'A' 或 'B'，代表模型认为更优的选项。
    """
    try:
        # 构建一个清晰、无歧义的对话式 Prompt
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "这是基准图像："},
                    {"type": "image", "image": anchor_img},
                    {"type": "text", "text": "下面是两张候选图像。请仔细比较并判断哪一张与基准图像在内容和风格上更相似？"},
                    {"type": "text", "text": "候选 A:"},
                    {"type": "image", "image": candidate_a_img},
                    {"type": "text", "text": "候选 B:"},
                    {"type": "image", "image": candidate_b_img},
                    {"type": "text", "text": "请只回答字母 'A' 或 'B'。"}
                ]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = processor(
            text=[text], 
            images=[anchor_img, candidate_a_img, candidate_b_img],
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=3, do_sample=False)
            generated_ids_trimmed = generated_ids[0, len(inputs.input_ids[0]):]
            output_text = processor.decode(generated_ids_trimmed, skip_special_tokens=True).strip().upper()
            
            # 优先匹配单独的 'A' 或 'B'
            if output_text == 'A' or output_text.startswith('A'):
                return 'A'
            elif output_text == 'B' or output_text.startswith('B'):
                return 'B'
            else:
                # 如果模型没有明确回答，默认维持原顺序以示稳定
                # print(f"模型回复模糊: '{output_text}', 默认维持原顺序 (A)")
                return 'A' 

    except Exception as e:
        print(f"错误: 比较候选图时失败: {e}")
        return 'A' # 出现错误时，默认维持原顺序

def rerank_images_pairwise(model, processor, anchor_path, candidate_paths, top_k_rerank=32):
    """
    使用成对比较的方法对候选图像列表进行重排序。
    可以指定只对前 top_k_rerank 个结果进行精细重排以提高效率。
    """
    print(f"处理 anchor: {os.path.basename(anchor_path)}")
    
    # 预加载所有图像，避免重复IO
    try:
        anchor_img = Image.open(anchor_path).convert('RGB')
        
        # 只加载需要处理的候选图
        valid_candidate_paths = [p for p in candidate_paths if os.path.exists(p)]
        if not valid_candidate_paths:
            print("警告: 没有有效的候选图像路径。")
            return candidate_paths
            
        candidate_images = [Image.open(p).convert('RGB') for p in valid_candidate_paths]
        # 创建一个路径到图像的映射，方便查找
        path_to_img_map = {path: img for path, img in zip(valid_candidate_paths, candidate_images)}

    except Exception as e:
        print(f"错误: 加载图像失败: {e}")
        return candidate_paths

    # 确定要重排序的范围
    rerank_paths = valid_candidate_paths[:top_k_rerank]
    remaining_paths = valid_candidate_paths[top_k_rerank:]
    n = len(rerank_paths)
    
    if n <= 1:
        return valid_candidate_paths

    # 使用冒泡排序逻辑对 Top-K 列表进行重排序
    print(f"开始对 Top-{n} 张候选图进行成对比较重排序...")
    for i in range(n):
        swapped = False
        pbar = tqdm(range(n - i - 1), desc=f"冒泡排序 Pass {i+1}/{n}", leave=False)
        for j in pbar:
            path_a = rerank_paths[j]
            path_b = rerank_paths[j + 1]
            
            img_a = path_to_img_map[path_a]
            img_b = path_to_img_map[path_b]

            # 让MLLM判断B是否比A更好
            preferred = compare_candidates(model, processor, anchor_img, img_a, img_b)
            
            # 如果模型认为B更相似 (preferred == 'B')，则B应该排在A前面，因此交换它们
            if preferred == 'B':
                rerank_paths[j], rerank_paths[j + 1] = rerank_paths[j + 1], rerank_paths[j]
                swapped = True
        
        if not swapped:
            print(f"列表在 Pass {i+1} 已有序，提前结束排序。")
            break
            
    # 合并重排序后的列表和未参与排序的剩余部分
    final_reranked_list = rerank_paths + remaining_paths
    return final_reranked_list


def calculate_golden_position(anchor_path, reranked_paths):
    """
    计算 golden image (第一张同类图像) 在重排序后列表中的位置 (1-based)。
    """
    try:
        # 从路径中提取类别名称，通常是父目录名
        anchor_class = os.path.basename(os.path.dirname(anchor_path)).lower()
        
        for i, candidate_path in enumerate(reranked_paths):
            candidate_class = os.path.basename(os.path.dirname(candidate_path)).lower()
            if anchor_class == candidate_class:
                return i + 1  # 返回 1-based 的位置
        
        return -1  # 表示在列表中未找到同类图像
        
    except Exception as e:
        print(f"错误: 计算 golden position 失败: {e}")
        return -1

def save_checkpoint(output_data, output_json_path):
    """
    保存中间结果到JSON文件。
    """
    try:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"检查点已保存: {len(output_data)} 个结果已写入 {output_json_path}")
    except Exception as e:
        print(f"错误: 保存检查点失败: {e}")

def main():
    # --- 配置路径 ---
    base_model_path = "./Qwen2.5-VL-7B-Instruct/Qwen/Qwen2.5-VL-7B-Instruct"
    lora_adapter_path = "/root/autodl-tmp/research-ms-loss/qwen2.5_reranker_lora_adapter"
    input_json_path = "tools/top32_results.json"
    output_json_path = "tools/qwen_reranked_top32.json"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_json_path):
        print(f"错误: 输入文件不存在 {input_json_path}")
        return
    
    # 加载模型和处理器
    model, processor = load_qwen25vl_model(base_model_path, lora_adapter_path)
    if model is None:
        return
    
    print("模型和处理器加载成功！")
    
    # 读取输入数据
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    print(f"加载了 {len(input_data)} 个查询任务。")
    
    # 处理每个查询
    output_data = []
    
    print(f"开始处理所有 {len(input_data)} 个查询...")
    
    for idx, item in enumerate(tqdm(input_data, desc="重排序查询进度")):
        try:
            anchor_path = item.get("anchor", item.get("query_image", ""))
            candidate_paths = item.get("top32", item.get("candidates", []))
            
            if not isinstance(candidate_paths, list) or (candidate_paths and isinstance(candidate_paths[0], dict)):
                candidate_paths = [c.get("image_path", c.get("path", "")) for c in candidate_paths]

            if not anchor_path or not candidate_paths:
                print(f"跳过查询 {idx + 1}: anchor 或候选图像为空。")
                continue
            
            print(f"\n--- 查询 {idx + 1}/{len(input_data)} ---")
            
            # 使用成对比较函数进行重排序
            reranked_paths = rerank_images_pairwise(model, processor, anchor_path, candidate_paths)
            
            # 计算 golden position
            golden_position = calculate_golden_position(anchor_path, reranked_paths)
            
            result = {
                "anchor": anchor_path,
                "top32": reranked_paths,
                "golden_position": golden_position
            }
            
            output_data.append(result)
            
            print(f"查询 {idx + 1} 处理完毕。Golden Position: {golden_position}")
            
            # 定期保存检查点 (例如每10个查询)
            if (idx + 1) % 10 == 0:
                save_checkpoint(output_data, output_json_path)
                
        except Exception as e:
            print(f"错误: 处理查询 {idx + 1} 时发生意外: {e}")
            continue
    
    # 保存最终的全部结果
    save_checkpoint(output_data, output_json_path)
    
    # --- 最终结果统计 ---
    valid_positions = [item['golden_position'] for item in output_data if item.get('golden_position', -1) > 0]
    
    if valid_positions:
        num_queries = len(output_data)
        num_valid = len(valid_positions)
        avg_position = sum(valid_positions) / num_valid
        top1_count = sum(1 for pos in valid_positions if pos == 1)
        top5_count = sum(1 for pos in valid_positions if pos <= 5)
        top10_count = sum(1 for pos in valid_positions if pos <= 10)
        
        print(f"\n{'='*20} 重排序结果统计 {'='*20}")
        print(f"总处理查询数: {num_queries}")
        print(f"有效 Golden Position 数: {num_valid}")
        print(f"平均 Golden Position: {avg_position:.2f}")
        print("-" * 55)
        print(f"Top-1 准确率: {top1_count}/{num_valid} ({top1_count/num_valid*100:.2f}%)")
        print(f"Top-5 准确率: {top5_count}/{num_valid} ({top5_count/num_valid*100:.2f}%)")
        print(f"Top-10 准确率: {top10_count}/{num_valid} ({top10_count/num_valid*100:.2f}%)")
        print("=" * 55)
    else:
        print("\n统计信息：没有找到有效的 Golden Position 结果。")
    
    print(f"\n所有结果已保存到: {output_json_path}")
    print("处理完成！")

if __name__ == "__main__":
    main()




