# prepare_rerank_dataset.py
# 功能: 在一个独立的、现代化的虚拟环境中，利用训练好的检索模型，
#       为后续的重排序大模型（如Qwen-2.5VL）生成LoRA微调所需的三元组数据集。


import os
import json
import random
import argparse
import re
from collections import OrderedDict, defaultdict

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =============================================================================
# 1. 导入模型结构定义
# =============================================================================
try:
    from ret_benchmark.modeling.backbone.bninception import BNInception
except ImportError:
    print("错误: 无法导入 'ret_benchmark' 包。")
    print("请确保您已经激活了正确的 conda 环境 (例如 'qwen')，并且在该环境下")
    print("进入项目根目录运行了 'python setup.py develop' 命令。")
    exit()

# =============================================================================
# 2. 配置区域
# =============================================================================
# CUB 数据集根目录
CUB_DATASET_ROOT = 'resource/datasets/CUB_200_2011/'
# 使用训练集来构建微调数据
TRAIN_FILE_LIST = os.path.join(CUB_DATASET_ROOT, 'train.txt')

# =============================================================================
# 3. 辅助函数和类
# =============================================================================

def load_model(weights_path, device):
    """构建模型并加载训练好的权重"""
    print("正在构建模型...")
    # 1. 构建骨干网络
    backbone = BNInception()
    
    # 2. 构建头部
    # 原项目的 LinearNorm 依赖 cfg 对象，我们创建一个功能相同的简化版
    class SimpleLinearNorm(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.fc = nn.Linear(in_channels, out_channels)
        
        def forward(self, x):
            # BNInception 的输出是 [batch, 1024, 1, 1] 的特征图
            # 需要先展平
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            # L2 归一化
            return nn.functional.normalize(x, p=2, dim=1)

    # BNInception 输出 1024 维特征, Head 输出 512 维
    head = SimpleLinearNorm(in_channels=1024, out_channels=512)
    
    # 3. 组合成完整模型
    full_model = nn.Sequential(OrderedDict([
        ('backbone', backbone),
        ('head', head)
    ]))

    print(f"正在从 '{weights_path}' 加载权重...")
    checkpoint = torch.load(weights_path, map_location=device)
    model_state_dict = checkpoint['model']
    full_model.load_state_dict(model_state_dict, strict=True)
    
    print("权重加载成功！")
    full_model.to(device)
    full_model.eval()
    return full_model

class SimpleImageDataset(Dataset):
    """一个简单的数据集类，用于按顺序加载图片进行特征提取"""
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        return self.transform(img)

def get_dataset_info(file_list_path):
    """读取 train.txt 文件，返回图片路径和标签列表"""
    img_paths = []
    labels = []
    with open(file_list_path, 'r') as f:
        for line in f:
            path, label = re.split(r',| ', line.strip())
            # 直接构建绝对路径
            img_paths.append(os.path.abspath(os.path.join(CUB_DATASET_ROOT, path)))
            labels.append(int(label))
    return img_paths, np.array(labels, dtype=int)

def get_transforms():
    """获取与训练时一致的图像预处理方法"""
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(227),
        T.ToTensor(),
        T.Normalize(mean=[0.4078, 0.4588, 0.5019], std=[0.0039, 0.0039, 0.0039]),
    ])

def extract_features(model, image_paths, transform, device, batch_size=128):
    """批量提取图片特征"""
    dataset = SimpleImageDataset(image_paths, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    features = []
    model.eval()
    with torch.no_grad():
        for batch_tensor in tqdm(dataloader, desc="正在提取特征"):
            batch_tensor = batch_tensor.to(device)
            batch_feats = model(batch_tensor)
            features.append(batch_feats.cpu().numpy())
            
    return np.vstack(features)

# =============================================================================
# 4. 主逻辑
# =============================================================================

def main():
    # --- 解析命令行参数 ---
    parser = argparse.ArgumentParser(description='Prepare Dataset for Re-ranking Model Fine-tuning in New Environment')
    parser.add_argument('--weights', required=True, help='Path to model weights file (e.g., best_model.pth)')
    parser.add_argument('--top_k', type=int, default=50, help='Top K results to search for hard negatives')
    parser.add_argument('--output_file', type=str, default='./rerank_finetune_dataset.json', help='Path to save the output JSON dataset')
    args = parser.parse_args()

    # --- 初始化 ---
    print("数据准备脚本启动...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"将使用设备: {device}")

    # --- 加载模型和数据 ---
    model = load_model(args.weights, device)
    train_paths, train_labels = get_dataset_info(TRAIN_FILE_LIST)
    transforms = get_transforms()
    
    label_to_indices = defaultdict(list)
    for idx, label in enumerate(train_labels):
        label_to_indices[label].append(idx)

    # --- 构建特征库 ---
    print("\n开始为训练集构建特征库...")
    gallery_features = extract_features(model, train_paths, transforms, device)
    gallery_features = gallery_features / np.linalg.norm(gallery_features, axis=1, keepdims=True)
    print("特征库构建完成！")

    # --- 生成三元组数据集 ---
    print(f"\n开始生成三元组数据 (Anchor, Positive, Hard Negative)...")
    finetune_dataset = []
    gallery_features_gpu = torch.from_numpy(gallery_features).to(device)

    for i in tqdm(range(len(train_paths)), desc="正在处理样本"):
        anchor_label = train_labels[i]
        anchor_path = train_paths[i]
        
        # 1. 寻找正样本 (Positive Sample)
        positive_indices = label_to_indices[anchor_label]
        positive_indices = [idx for idx in positive_indices if idx != i]
        if not positive_indices:
            continue
        positive_idx = random.choice(positive_indices)
        positive_path = train_paths[positive_idx]

        # 2. 挖掘难负样本 (Hard Negative Mining)
        anchor_feature = gallery_features_gpu[i:i+1]
        similarities = torch.matmul(anchor_feature, gallery_features_gpu.T).squeeze(0)
        similarities[i] = -1.0
        
        sorted_indices = torch.argsort(similarities, descending=True)
        
        hard_negative_path = None
        for retrieved_idx in sorted_indices[:args.top_k].cpu().numpy():
            if train_labels[retrieved_idx] != anchor_label:
                hard_negative_path = train_paths[retrieved_idx]
                break
        
        if hard_negative_path:
            finetune_dataset.append({
                "anchor": anchor_path,
                "positive": positive_path,
                "negative": hard_negative_path
            })

    # --- 保存数据集 ---
    print(f"\n数据集生成完毕！共包含 {len(finetune_dataset)} 个三元组。")
    print(f"正在将数据集保存到: {args.output_file}")
    with open(args.output_file, 'w') as f:
        json.dump(finetune_dataset, f, indent=4)
    print("保存成功！")

if __name__ == '__main__':
    main()
