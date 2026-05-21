import os
import json
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from qwen_vl_utils import process_vision_info as qwen_process_vision_info

def load_model_and_processor(base_model_path: str, lora_adapter_path: str):
    """加载基础模型和LoRA适配器"""
    print("正在加载模型...")
    processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map="auto"
    )
    
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    model.eval()
    
    return model, processor

def predict_image_pair(model, processor, anchor_path: str, other_path: str):
    """预测两张图片是否为同一类别"""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": os.path.abspath(anchor_path)},
                {"type": "image", "image": os.path.abspath(other_path)},
                {"type": "text", "text": "请判断这两张图片中的鸟是否为同一类别？请回答\"是\"或\"否\"。"}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = qwen_process_vision_info(messages)
    
    inputs = processor(
        text=[text],
        images=[image_inputs],
        padding=True,
        truncation=True,
        max_length=2048,
        return_tensors="pt"
    )
    
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=0.0,
            pad_token_id=processor.tokenizer.eos_token_id
        )
        
        generated_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
        
        # 提取回答
        if "assistant" in generated_text:
            answer = generated_text.split("assistant")[-1].strip()
        else:
            answer = generated_text.strip()
        
        if "是" in answer:
            return "是"
        elif "否" in answer:
            return "否"
        else:
            return "未知"

def find_failure_cases():
    """找出failure cases并保存完整三元组路径"""
    
    # 配置路径
    base_model_path = "./Qwen2.5-VL-7B-Instruct/Qwen/Qwen2.5-VL-7B-Instruct"
    lora_adapter_path = "/root/autodl-tmp/research-ms-loss/qwen2.5_reranker_lora_adapter"
    eval_json_path = "./rerank_eval.json"
    output_json_path = "./failure_cases_triplets.json"
    
    # 加载模型
    model, processor = load_model_and_processor(base_model_path, lora_adapter_path)
    
    # 加载评估数据
    print("正在加载评估数据...")
    with open(eval_json_path, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)
    
    failure_cases = []
    total_samples = 0
    correct_predictions = 0
    
    print("开始评估...")
    for i, item in enumerate(eval_data):
        anchor_path = item["anchor"]
        positive_path = item["positive"]
        negative_path = item["negative"]
        
        print(f"处理 {i+1}/{len(eval_data)}: {os.path.basename(anchor_path)}")
        
        is_failure = False
        failure_type = []
        
        try:
            # 评估正样本对 (anchor vs positive)，期望回答"是"
            pos_prediction = predict_image_pair(model, processor, anchor_path, positive_path)
            total_samples += 1
            
            if pos_prediction == "是":
                correct_predictions += 1
                print(f"  正样本预测正确: '是'")
            else:
                is_failure = True
                failure_type.append("positive_failure")
                print(f"  正样本预测错误: 期望'是', 预测'{pos_prediction}'")
            
        except Exception as e:
            print(f"  正样本预测失败: {str(e)}")
            is_failure = True
            failure_type.append("positive_error")
        
        try:
            # 评估负样本对 (anchor vs negative)，期望回答"否"
            neg_prediction = predict_image_pair(model, processor, anchor_path, negative_path)
            total_samples += 1
            
            if neg_prediction == "否":
                correct_predictions += 1
                print(f"  负样本预测正确: '否'")
            else:
                is_failure = True
                failure_type.append("negative_failure")
                print(f"  负样本预测错误: 期望'否', 预测'{neg_prediction}'")
            
        except Exception as e:
            print(f"  负样本预测失败: {str(e)}")
            is_failure = True
            failure_type.append("negative_error")
        
        # 如果任一预测错误，记录完整三元组为failure case
        if is_failure:
            failure_cases.append({
                "anchor": anchor_path,
                "positive": positive_path,
                "negative": negative_path,
                "failure_type": failure_type
            })
    
    # 计算准确率
    accuracy = correct_predictions / total_samples if total_samples > 0 else 0
    
    # 保存结果
    print(f"\n=== 评估统计 ===")
    print(f"总样本数: {total_samples}")
    print(f"正确预测: {correct_predictions}")
    print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"失败三元组数: {len(failure_cases)}")
    print(f"正在保存到: {output_json_path}")
    
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(failure_cases, f, ensure_ascii=False, indent=2)
    
    print("完成！")
    
    # 打印前几个例子
    if failure_cases:
        print(f"\n前3个failure cases:")
        for i, case in enumerate(failure_cases[:3]):
            print(f"{i+1}. Anchor: {case['anchor']}")
            print(f"   Positive: {case['positive']}")
            print(f"   Negative: {case['negative']}")
            print(f"   失败类型: {case['failure_type']}")

if __name__ == "__main__":
    find_failure_cases()
  
    