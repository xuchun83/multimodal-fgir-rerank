import json
import os
import torch
import re
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel

# --- 模型加载函数保持不变 ---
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

# --- 优化的描述生成函数保持不变 ---
def generate_descriptions_batch(model, processor, image_map):
    """
    为一组图像批量生成描述。
    *** 使用专家角色Prompt，强制模型输出用于物种识别的核心特征 ***
    """
    print(f"正在为 {len(image_map)} 张图片批量生成【专家级】描述...")
    
    image_paths = list(image_map.keys())
    images = list(image_map.values())
    
    prompts = []
    
    prompt_text = (
        "你是一位专业的鸟类学家。你的任务是只描述图片中鸟类的核心识别特征。"
        "请关注并描述：1. 主要羽毛颜色和分布。2. 喙的形状和颜色。3. 任何独特的身体标记（例如，条纹、斑点、冠羽）。"
        "绝对不要描述背景、树枝、光线或图片的整体风格。"
    )
    
    for _ in images:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text)

    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)

    outputs = processor.batch_decode(generated_ids, skip_special_tokens=True)
    
    descriptions = {}
    print("生成完毕，正在清理和后处理描述文本...")
    for i, path in enumerate(image_paths):
        full_output = outputs[i]
        
        if "assistant\n" in full_output:
            clean_output = full_output.split("assistant\n", 1)[-1]
        else:
            clean_output = full_output
            
        clean_output = re.sub(r'<[^>]+>|{[^}]+}', '', clean_output)
        known_garbage = ['useRal', 'Guna', '']
        for garbage in known_garbage:
            clean_output = clean_output.replace(garbage, '')
        clean_output = re.sub(r'\s+', ' ', clean_output).strip()
        if not clean_output:
            clean_output = "无法生成有效的描述。"
            
        descriptions[path] = clean_output

    print("所有描述已清理完毕。")
    return descriptions

# --- 优化的比较函数保持不变 ---
def compare_candidates_with_desc(model, processor, anchor_img, anchor_desc, cand_a_img, cand_a_desc, cand_b_img, cand_b_desc):
    """
    让模型结合图像和文字描述进行比较。
    *** 使用专家角色Prompt，强制模型进行精确的物种匹配 ***
    """
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "你是一位专业的鸟类学家，你的任务是进行精确的物种匹配。"},
                    {"type": "text", "text": f"这是基准图像及其专家描述：\n描述: {anchor_desc}"},
                    {"type": "image", "image": anchor_img},
                    {"type": "text", "text": "下面是两张候选图像及其专家描述。"},
                    {"type": "text", "text": f"候选 A:\n描述: {cand_a_desc}"},
                    {"type": "image", "image": cand_a_img},
                    {"type": "text", "text": f"候选 B:\n描述: {cand_b_desc}"},
                    {"type": "image", "image": cand_b_img},
                    
                    {"type": "text", "text": (
                        "关键任务：基于以上信息，判断候选 A 和 B 中，哪一个的鸟类物种与基准图像中的鸟类物种【完全相同】？"
                        "你的决策【唯一标准】是【物种识别的准确性】。忽略所有其他因素，例如拍摄角度、姿态、背景或光照条件。"
                        "请只回答最终判断的字母 'A' 或 'B'。"
                    )}
                ]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        inputs = processor(
            text=[text], 
            images=[anchor_img, cand_a_img, cand_b_img],
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=3, do_sample=False)
            generated_ids_trimmed = generated_ids[0, len(inputs.input_ids[0]):]
            output_text = processor.decode(generated_ids_trimmed, skip_special_tokens=True).strip().upper()
            
            if output_text.startswith('B'):
                return 'B'
            else:
                return 'A'

    except Exception as e:
        print(f"错误: 使用描述进行比较时失败: {e}")
        return 'A'

# --- rerank_images_with_descriptions 函数保持不变 ---
def rerank_images_with_descriptions(model, processor, anchor_path, candidate_paths, top_k_rerank=32):
    print(f"处理 anchor: {os.path.basename(anchor_path)}")
    
    try:
        anchor_img = Image.open(anchor_path).convert('RGB')
        valid_candidate_paths = [p for p in candidate_paths if os.path.exists(p)]
        if not valid_candidate_paths:
            print("警告: 没有有效的候选图像路径。")
            return candidate_paths
            
        path_to_img_map = {path: Image.open(path).convert('RGB') for path in valid_candidate_paths}
        path_to_img_map[anchor_path] = anchor_img

    except Exception as e:
        print(f"错误: 加载图像失败: {e}")
        return candidate_paths

    path_to_desc_map = generate_descriptions_batch(model, processor, path_to_img_map)
    anchor_desc = path_to_desc_map.get(anchor_path, "描述生成失败。")

    rerank_paths = valid_candidate_paths[:top_k_rerank]
    remaining_paths = valid_candidate_paths[top_k_rerank:]
    n = len(rerank_paths)
    
    if n <= 1:
        return valid_candidate_paths

    print(f"开始对 Top-{n} 张候选图进行（含描述）成对比较重排序...")
    for i in range(n):
        swapped = False
        pbar = tqdm(range(n - i - 1), desc=f"冒泡排序 Pass {i+1}/{n}", leave=False)
        for j in pbar:
            path_a, path_b = rerank_paths[j], rerank_paths[j + 1]
            img_a, img_b = path_to_img_map[path_a], path_to_img_map[path_b]
            desc_a = path_to_desc_map.get(path_a, "描述生成失败。")
            desc_b = path_to_desc_map.get(path_b, "描述生成失败。")

            preferred = compare_candidates_with_desc(
                model, processor, anchor_img, anchor_desc, img_a, desc_a, img_b, desc_b
            )
            
            if preferred == 'B':
                rerank_paths[j], rerank_paths[j + 1] = rerank_paths[j + 1], rerank_paths[j]
                swapped = True
        
        if not swapped:
            print(f"列表在 Pass {i+1} 已有序，提前结束排序。")
            break
            
    final_reranked_list = rerank_paths + remaining_paths
    return final_reranked_list

# --- 其他辅助函数保持不变 ---
def calculate_golden_position(anchor_path, reranked_paths):
    try:
        anchor_class = os.path.basename(os.path.dirname(anchor_path)).lower()
        for i, candidate_path in enumerate(reranked_paths):
            candidate_class = os.path.basename(os.path.dirname(candidate_path)).lower()
            if anchor_class == candidate_class:
                return i + 1
        return -1
    except Exception as e:
        print(f"错误: 计算 golden position 失败: {e}")
        return -1

def save_final_results(output_data, output_json_path):
    try:
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\n所有结果已成功保存到: {output_json_path}")
    except Exception as e:
        print(f"错误: 保存最终结果失败: {e}")

# ==============================================================================
# == 主函数 (main) 已根据您的最新要求进行修改 ==
# ==============================================================================
def main():
    # --- 配置路径 ---
    base_model_path = "./Qwen2.5-VL-7B-Instruct/Qwen/Qwen2.5-VL-7B-Instruct"
    lora_adapter_path = "/root/autodl-tmp/research-ms-loss/qwen2.5_reranker_lora_adapter"
    input_json_path = "tools/vs/100.stratified.test.json"
    output_json_path = "tools/vs/vs100.json"
    
    if not os.path.exists(input_json_path):
        print(f"错误: 输入文件不存在 {input_json_path}")
        return
    
    model, processor = load_qwen25vl_model(base_model_path, lora_adapter_path)
    if model is None: return
    
    print("模型和处理器加载成功！")
    
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    # --- 修改1：移除[:1]的限制，处理文件中的所有数据 ---
    data_to_process = input_data
    print(f"加载了 {len(data_to_process)} 个查询任务，将处理所有任务。")
    
    output_data = []
    # --- 新增2：初始化用于计算准确率的计数器 ---
    top1_success_count = 0
    
    for idx, item in enumerate(tqdm(data_to_process, desc="重排序查询进度")):
        try:
            original_id = item.get("id") 
            anchor_path = item.get("anchor", "")
            candidate_paths = item.get("top32", [])
            original_golden_pos = item.get("golden_position")
            
            if not anchor_path or not candidate_paths:
                print(f"跳过查询 (ID: {original_id}): anchor 或候选图像为空。")
                continue
            
            print(f"\n--- 查询 {idx + 1}/{len(data_to_process)} (ID: {original_id}) ---")
            
            reranked_paths = rerank_images_with_descriptions(
                model, processor, anchor_path, candidate_paths
            )
            
            new_golden_pos = calculate_golden_position(anchor_path, reranked_paths)
            
            # --- 新增3：检查 rerank 后 golden position 是否为1，并计数 ---
            if new_golden_pos == 1:
                top1_success_count += 1
            
            result = {
                "id": original_id,
                "anchor": anchor_path,
                "top32": reranked_paths,
                "golden_position": new_golden_pos,
                "original_golden_position": original_golden_pos
            }
            
            output_data.append(result)
            print(f"查询 (ID: {original_id}) 处理完毕。Golden Position: {original_golden_pos} -> {new_golden_pos}")

        except Exception as e:
            print(f"错误: 处理查询 (ID: {original_id}) 时发生意外: {e}")
            continue
    
    # 保存最终的全部结果
    save_final_results(output_data, output_json_path)
    
    # ======================================================
    # == 新增4：计算并打印最终的 Top-1 准确率 ==
    # ======================================================
    total_processed = len(output_data)
    if total_processed > 0:
        top1_accuracy = (top1_success_count / total_processed) * 100
        print(f"\n{'='*20} 最终结果统计 {'='*20}")
        print(f"总处理查询数: {total_processed}")
        print(f"Top-1 成功数: {top1_success_count}")
        print(f"Top-1 准确率: {top1_accuracy:.2f}%")
        print("=" * 54)
    else:
        print("\n未处理任何有效数据，无法计算准确率。")

    print("处理完成！")


if __name__ == "__main__":
    main()