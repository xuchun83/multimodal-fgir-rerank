# 将tools/failure_top32.json中golden position大于28的7个anchor 和它对应的32张图像进行重排序，得到tools/3.reranked_failure_golden_pos_gt15.json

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
        processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            trust_remote_code=True,
            device_map="auto"
        )
        print(f"模型类型: {base_model.config.model_type}")
        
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
            
            if output_text == 'A' or output_text.startswith('A'):
                return 'A'
            elif output_text == 'B' or output_text.startswith('B'):
                return 'B'
            else:
                return 'A' 

    except Exception as e:
        print(f"错误: 比较候选图时失败: {e}")
        return 'A'

def rerank_images_pairwise(model, processor, anchor_path, candidate_paths, top_k_rerank=32):
    """
    使用成对比较的方法对候选图像列表进行重排序。
    """
    print(f"处理 anchor: {os.path.basename(anchor_path)}")
    try:
        anchor_img = Image.open(anchor_path).convert('RGB')
        valid_candidate_paths = [p for p in candidate_paths if os.path.exists(p)]
        if not valid_candidate_paths:
            print("警告: 没有有效的候选图像路径。")
            return candidate_paths
        
        path_to_img_map = {path: Image.open(path).convert('RGB') for path in valid_candidate_paths}

    except Exception as e:
        print(f"错误: 加载图像失败: {e}")
        return candidate_paths

    rerank_paths = valid_candidate_paths[:top_k_rerank]
    remaining_paths = valid_candidate_paths[top_k_rerank:]
    n = len(rerank_paths)
    
    if n <= 1:
        return valid_candidate_paths

    print(f"开始对 Top-{n} 张候选图进行成对比较重排序...")
    for i in range(n):
        swapped = False
        pbar = tqdm(range(n - i - 1), desc=f"冒泡排序 Pass {i+1}/{n}", leave=False)
        for j in pbar:
            path_a = rerank_paths[j]
            path_b = rerank_paths[j + 1]
            img_a = path_to_img_map[path_a]
            img_b = path_to_img_map[path_b]
            preferred = compare_candidates(model, processor, anchor_img, img_a, img_b)
            if preferred == 'B':
                rerank_paths[j], rerank_paths[j + 1] = rerank_paths[j + 1], rerank_paths[j]
                swapped = True
        if not swapped:
            print(f"列表在 Pass {i+1} 已有序，提前结束排序。")
            break
            
    return rerank_paths + remaining_paths

def calculate_golden_position(anchor_path, reranked_paths):
    """
    计算 golden image 在重排序后列表中的位置 (1-based)。
    """
    try:
        anchor_class = os.path.basename(os.path.dirname(anchor_path)).lower()
        for i, candidate_path in enumerate(reranked_paths):
            if anchor_class == os.path.basename(os.path.dirname(candidate_path)).lower():
                return i + 1
        return -1
    except Exception as e:
        print(f"错误: 计算 golden position 失败: {e}")
        return -1

def save_checkpoint(output_data, output_json_path):
    """
    保存最终结果到JSON文件。
    """
    try:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"结果已保存: {len(output_data)} 个条目已写入 {output_json_path}")
    except Exception as e:
        print(f"错误: 保存检查点失败: {e}")

# --- main 函数是唯一进行修改的地方 ---
def main():
    # --- 配置路径 ---
    base_model_path = "./Qwen2.5-VL-7B-Instruct/Qwen/Qwen2.5-VL-7B-Instruct"
    lora_adapter_path = "/root/autodl-tmp/research-ms-loss/qwen2.5_reranker_lora_adapter"
    
    # 修改1：更改输入JSON文件
    input_json_path = "tools/failure_top32.json"
    # 相应地，更新输出文件名以反映内容
    output_json_path = "tools/3.reranked_failure_golden_pos_gt15.json"
    
    if not os.path.exists(input_json_path):
        print(f"错误: 输入文件不存在 {input_json_path}")
        return
    
    model, processor = load_qwen25vl_model(base_model_path, lora_adapter_path)
    if model is None:
        return
    
    print("模型和处理器加载成功！")
    
    with open(input_json_path, 'r', encoding='utf-8') as f:
        all_input_data = json.load(f)
    
    # 修改2：只处理golden_position > 15的项目
    data_to_process = [item for item in all_input_data if item.get('golden_position', -1) > 28]
    
    print(f"\n成功加载 {len(all_input_data)} 个总查询。将只对 golden_position > 28 的 {len(data_to_process)} 个进行重排序。")
    
    output_data = []
    
    for idx, item in enumerate(tqdm(data_to_process, desc=f"重排序 golden_position > 28 的查询")):
        try:
            anchor_path = item.get("anchor", item.get("query_image", ""))
            candidate_paths = item.get("top32", item.get("candidates", []))
            
            if isinstance(candidate_paths, list) and candidate_paths and isinstance(candidate_paths[0], dict):
                candidate_paths = [c.get("image_path", c.get("path", "")) for c in candidate_paths]

            if not anchor_path or not candidate_paths:
                print(f"跳过查询 {idx + 1}: anchor 或候选图像为空。")
                continue
            
            print(f"\n--- 查询 {idx + 1}/{len(data_to_process)} (原始 golden_position: {item.get('golden_position', -1)}) ---")
            
            reranked_paths = rerank_images_pairwise(model, processor, anchor_path, candidate_paths)
            golden_position = calculate_golden_position(anchor_path, reranked_paths)
            
            output_data.append({
                "anchor": anchor_path,
                "top32": reranked_paths,
                "golden_position": golden_position,
                "original_golden_position": item.get('golden_position', -1)  # 保留原始位置信息
            })
            
            print(f"查询 {idx + 1} 处理完毕。原始 Golden Position: {item.get('golden_position', -1)} -> 新 Golden Position: {golden_position}")
            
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
        
        print(f"\n{'='*20} 重排序结果统计 {'='*20}")
        print(f"总处理查询数: {num_queries}")
        print(f"有效查询数: {num_valid}")
        print(f"平均 Golden Position: {avg_position:.2f}")
        print(f"Top-1 准确率: {top1_count/num_valid*100:.2f}% ({top1_count}/{num_valid})")
        print(f"Top-5 准确率: {top5_count/num_valid*100:.2f}% ({top5_count}/{num_valid})")
        print("=" * 55)
    
if __name__ == "__main__":
    main()