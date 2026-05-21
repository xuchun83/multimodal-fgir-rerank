import os
import json
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Any

import torch
from torch.utils.data import Dataset

import transformers
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    HfArgumentParser,
    Qwen2_5_VLForConditionalGeneration,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from sklearn.metrics import accuracy_score

from qwen_vl_utils import process_vision_info as qwen_process_vision_info


# =============================================================================
# 1. 辅助函数: 从消息中提取图像信息
# =============================================================================
def process_vision_info(messages: List[Dict]) -> (List[Any], List[Any]):
    """从 message 列表中提取所有图像路径"""
    images = []
    for msg in messages:
        if msg["role"] == "user":
            if isinstance(msg["content"], list):
                for content in msg["content"]:
                    if content["type"] == "image":
                        images.append(content["image"])
    return images, None # 本项目中没有视频

# =============================================================================
# 2. 命令行参数定义
# =============================================================================
@dataclass
class ScriptArguments:
    model_path: str = "./Qwen2.5-VL-7B-Instruct/Qwen/Qwen2.5-VL-7B-Instruct"
    train_dataset_path: str = "./rerank_train.json"
    eval_dataset_path: str = "./rerank_eval.json"
    output_dir: str = "./qwen2.5_reranker_lora_adapter"        # LoRA 权重保存路径
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    learning_rate: float = 1e-4

# =============================================================================
# 3. 自定义数据集类
# =============================================================================
class RerankFinetuneDataset(Dataset):
    """
    读取三元组JSON文件，并为每个三元组生成一个正样本和一个负样本。
    每个样本都将被构造成Qwen2.5-VL期望的对话格式 (messages)。
    """
    def __init__(self, json_path: str):
        super().__init__()
        print(f"正在从 {json_path} 加载数据...")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"数据加载完成，共 {len(self.data)} 个三元组。")

    def __len__(self):
        # 每个三元组产生一个正样本 (anchor, positive) 和一个负样本 (anchor, negative)
        return len(self.data) * 2

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        is_positive_pair = (idx % 2 == 0)   # 偶数索引为正样本，奇数索引为负样本
        data_idx = idx // 2
        item = self.data[data_idx]
        
        anchor_path = os.path.abspath(item["anchor"])
        
        if is_positive_pair:
            other_path = os.path.abspath(item["positive"])
            answer_text = "是"
        else:
            other_path = os.path.abspath(item["negative"])
            answer_text = "否"

        # 构建符合Qwen-VL Processor期望的对话消息格式
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": anchor_path},
                    {"type": "image", "image": other_path},
                    {"type": "text", "text": "请判断这两张图片中的鸟是否为同一类别？请回答“是”或“否”。"}
                ]
            },
            {
                "role": "assistant",
                "content": answer_text
            }
        ]
        return {"messages": messages}

# =============================================================================
# 4. 自定义数据整理器 (Data Collator)
# =============================================================================
class RerankDataCollator:
    """
    使用 Qwen2.5-VL 的 Processor 来把一批 (messages) 打包成模型输入。
    显式实现 __init__，避免 dataclass 相关构造问题。
    """
    def __init__(self, processor: AutoProcessor, max_length: int = 2048):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, instances: List[Dict]) -> Dict[str, torch.Tensor]:
        msgs_list = [ins["messages"] for ins in instances]

        texts = []
        images_batch = []
        videos_batch = []

        for messages in msgs_list:
            # 1) 用 chat 模板把文本串起来（不要立刻 tokenize）
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)

            # 2) 官方工具：解析 messages 里的图像/视频并对齐
            image_inputs, video_inputs = qwen_process_vision_info(messages)
            images_batch.append(image_inputs)
            videos_batch.append(video_inputs)

        # 3) 让 processor 统一打包为张量
        batch = self.processor(
            text=texts,
            images=images_batch,   # 与 messages 一一对齐的“每样本多图”列表
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # 4) 监督式微调：labels = input_ids（按需再做掩码）
        batch["labels"] = batch["input_ids"].clone()
        return batch


# =============================================================================
# 5. 评估指标计算函数
# =============================================================================

# 在主函数外部定义一个全局变量，以便闭包可以捕获它
processor_for_metrics = None

def preprocess_logits_for_metrics(logits, labels):
    """
    在累积 logits 前进行预处理，只保留最后一个 token 的 logits，以节省显存。
    """
    if isinstance(logits, tuple):
        logits = logits[0]
    
    # 找到每个序列中最后一个非-100的标签位置（即最后一个有效token）
    # labels 的形状是 (batch_size, sequence_length)
    mask = labels != -100
    sequence_lengths = mask.sum(dim=-1) - 1
    
    # 提取最后一个有效 token 的 logits
    # logits 的形状是 (batch_size, sequence_length, vocab_size)
    last_token_logits = logits[torch.arange(logits.shape[0]), sequence_lengths]
    
    # 返回的形状是 (batch_size, vocab_size)，大大减小了尺寸
    return last_token_logits


def compute_metrics(eval_pred):
    # eval_pred 是一个元组，其中 logits 和 labels 都已经是 NumPy 数组
    logits, labels = eval_pred
    
    yes_token_id = processor_for_metrics.tokenizer.encode("是", add_special_tokens=False)[0]
    no_token_id = processor_for_metrics.tokenizer.encode("否", add_special_tokens=False)[0]

    # 1. 使用 NumPy 的语法 .astype(int) 来进行类型转换
    preds = (logits[:, yes_token_id] > logits[:, no_token_id]).astype(int)
    
    # 2. 直接使用 np.array 创建 gts，保持数据类型统一
    gts = np.array([1 if i % 2 == 0 else 0 for i in range(len(preds))])

    # accuracy_score 天然支持 NumPy 数组
    return {"accuracy": accuracy_score(gts, preds)}

# =============================================================================
# 6. 主训练逻辑
# =============================================================================
def train():
    global processor_for_metrics
    
    # 参数解析
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    
    print("="*30)
    print("开始 LoRA 微调任务")
    print(f"模型路径: {script_args.model_path}")
    print(f"训练集: {script_args.train_dataset_path}")
    print(f"验证集: {script_args.eval_dataset_path}")
    print(f"输出目录: {script_args.output_dir}")
    print("="*30)
    
    # 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    print("正在加载 Processor...")
    processor = AutoProcessor.from_pretrained(script_args.model_path, trust_remote_code=True)
    processor_for_metrics = processor # 将其赋给全局变量

    print("正在加载 Qwen2.5-VL 模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        script_args.model_path,
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    model.config.use_cache = False # 与 gradient checkpointing 互斥

    # Lora 配置
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    
    # 输出可训练参数信息
    model.print_trainable_parameters()

    train_dataset = RerankFinetuneDataset(script_args.train_dataset_path)
    eval_dataset = RerankFinetuneDataset(script_args.eval_dataset_path)
    data_collator = RerankDataCollator(processor)

    training_args = TrainingArguments(
        output_dir=script_args.output_dir,
        num_train_epochs=script_args.num_train_epochs,
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        per_device_eval_batch_size=4,   
        gradient_accumulation_steps=8,  # 梯度累积，等效增大 batch size
        learning_rate=script_args.learning_rate,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        eval_accumulation_steps=16,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="tensorboard",
        logging_dir=f"{script_args.output_dir}/logs",
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    print("一切准备就绪，开始微调训练...")
    trainer.train()

    print("训练完成！正在保存最佳模型权重...")
    trainer.save_model()
    processor.save_pretrained(script_args.output_dir)
    print(f"最佳模型已成功保存到: {script_args.output_dir}")

# =============================================================================
# 7. 脚本启动入口
# =============================================================================
if __name__ == "__main__":
    train()