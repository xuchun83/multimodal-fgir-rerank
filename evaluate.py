import os
import shutil
import re
from collections import OrderedDict

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm

# =============================================================================
# 1. 导入模型结构定义
# =============================================================================

try:
    from ret_benchmark.modeling.backbone.bninception import BNInception
    from ret_benchmark.modeling.heads.linear_norm import LinearNorm
except ImportError:
    print("错误: 无法导入 'ret_benchmark' 包。")
    print("请确保您已经激活了正确的 conda 环境，并且在该环境下")
    print("进入项目根目录运行了 'python setup.py develop' 命令。")
    exit()

# =============================================================================
# 2. 配置区域 
# =============================================================================
# 模型权重文件路径
MODEL_WEIGHTS_PATH = '/root/autodl-tmp/research-ms-loss/output/best_model.pth'
# CUB 数据集根目录
CUB_DATASET_ROOT = 'resource/datasets/CUB_200_2011/'
# 测试集文件列表
TEST_FILE_LIST = os.path.join(CUB_DATASET_ROOT, 'test.txt')
# 失败案例保存目录
FAILURE_CASE_DIR = './case'
# 要评估的 Recall@K 值
RECALL_K_VALUES = [1, 2, 4, 8, 16, 32]


# =============================================================================
# 3. 辅助函数
# =============================================================================

def load_model(weights_path, device):
    """构建模型并加载训练好的权重"""
    print("正在构建模型...")
    # 1. 构建完整的模型结构 (Backbone + Head)
    backbone = BNInception()
    # BNInception 输出 1024 维特征, Head 输出 512 维
    # 注意：这里的 LinearNorm 定义与原项目不同，因为它不需要 cfg 对象
    # 我们需要创建一个简单的版本或者直接使用 nn.Linear
    class SimpleLinearNorm(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.fc = nn.Linear(in_channels, out_channels)
        
        def forward(self, x):
            # 展平特征
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            # L2 归一化
            return nn.functional.normalize(x, p=2, dim=1)

    head = SimpleLinearNorm(in_channels=1024, out_channels=512)
    
    full_model = nn.Sequential(OrderedDict([
        ('backbone', backbone),
        ('head', head)
    ]))

    print(f"正在从 '{weights_path}' 加载权重...")
    # 2. 加载权重文件
    checkpoint = torch.load(weights_path, map_location=device)
    
    # 3. 处理权重字典
    model_state_dict = checkpoint['model']
    
    # 4. 加载权重到模型
    full_model.load_state_dict(model_state_dict, strict=True)
    
    print("权重加载成功！")
    full_model.to(device)
    full_model.eval() # 设置为评估模式
    return full_model

def get_dataset_info(file_list_path):
    """读取 test.txt 文件，返回图片路径和标签列表"""
    img_paths = []
    labels = []
    with open(file_list_path, 'r') as f:
        for line in f:
            path, label = re.split(r',| ', line.strip())
            img_paths.append(os.path.join(CUB_DATASET_ROOT, path))
            labels.append(int(label))
    return img_paths, np.array(labels, dtype=int)

def get_transforms():
    """获取与训练时一致的图像预处理方法"""
    # 这些参数来源于旧项目的配置文件
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(227),
        T.ToTensor(),
        T.Normalize(mean=[0.4078, 0.4588, 0.5019], std=[0.0039, 0.0039, 0.0039]),
    ])

def extract_features(model, image_paths, transform, device, batch_size=64):
    """批量提取图片特征"""
    features = []
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="正在提取特征"):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = [transform(Image.open(p).convert('RGB')) for p in batch_paths]
            batch_tensor = torch.stack(batch_images).to(device)
            batch_feats = model(batch_tensor)
            features.append(batch_feats.cpu().numpy())
            
    return np.vstack(features)

# =============================================================================
# 4. 主逻辑
# =============================================================================

def main():
    # --- 初始化 ---
    print("评估脚本启动...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"将使用设备: {device}")

    if os.path.exists(FAILURE_CASE_DIR):
        print(f"警告: 失败案例目录 '{FAILURE_CASE_DIR}' 已存在，将清空并重建。")
        shutil.rmtree(FAILURE_CASE_DIR)
    os.makedirs(FAILURE_CASE_DIR)
    print(f"失败案例将保存在: '{FAILURE_CASE_DIR}'")

    # --- 加载模型和数据 ---
    model = load_model(MODEL_WEIGHTS_PATH, device)
    test_paths, test_labels = get_dataset_info(TEST_FILE_LIST)
    transforms = get_transforms()

    # --- 构建特征库 ---
    print("\n开始为测试集构建特征库...")
    gallery_features = extract_features(model, test_paths, transforms, device)
    gallery_features = gallery_features / np.linalg.norm(gallery_features, axis=1, keepdims=True)
    print("特征库构建完成！")

    # --- 开始评估 ---
    print("\n开始评估召回率 (Recall@K)...")
    num_queries = len(test_paths)
    recall_counters = {k: 0 for k in RECALL_K_VALUES}
    
    gallery_features_gpu = torch.from_numpy(gallery_features).to(device)

    for i in tqdm(range(num_queries), desc="正在评估"):
        query_feature = gallery_features_gpu[i:i+1]
        query_label = test_labels[i]
        query_path = test_paths[i]

        similarities = torch.matmul(query_feature, gallery_features_gpu.T).squeeze(0)
        similarities[i] = -1.0 
        
        sorted_indices = torch.argsort(similarities, descending=True)
        retrieved_labels = test_labels[sorted_indices.cpu().numpy()]

        # --- 检查是否命中 & 保存失败案例 ---
        if retrieved_labels[0] != query_label:
            top1_incorrect_path = test_paths[sorted_indices[0].item()]
            top1_incorrect_label = retrieved_labels[0]
            
            case_save_path = os.path.join(FAILURE_CASE_DIR, f"query_{i}_label_{query_label}")
            os.makedirs(case_save_path, exist_ok=True)
            
            shutil.copy(query_path, os.path.join(case_save_path, f"query_img_label_{query_label}.jpg"))
            shutil.copy(top1_incorrect_path, os.path.join(case_save_path, f"retrieved_top1_label_{top1_incorrect_label}.jpg"))

        for k in RECALL_K_VALUES:
            if query_label in retrieved_labels[:k]:
                recall_counters[k] += 1

    # --- 打印最终结果 ---
    print("\n" + "="*30)
    print(" 模型评估结果")
    print("="*30)
    for k in RECALL_K_VALUES:
        accuracy = (recall_counters[k] / num_queries) * 100
        print(f"Recall@{k:<2}: {accuracy:.2f}%")
    print("="*30)
    
    num_failures = num_queries - recall_counters[1]
    print(f"\n评估完成！共发现 {num_failures} 个 Top-1 失败案例，已保存在 '{FAILURE_CASE_DIR}' 目录中。")


if __name__ == '__main__':
    main()
