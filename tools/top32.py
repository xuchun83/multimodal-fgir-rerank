# Final Top32 Search Script
# 这个代码本来是生成top32_results.json文件的，后来我改成了加id就变成了tools/top32_results_with_id.json文件
import os
import json
import torch
import numpy as np
import re
from collections import OrderedDict, defaultdict
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# 从项目文件中导入必要的模块
from ret_benchmark.config import cfg
from ret_benchmark.data.datasets.base_dataset import BaseDataSet
from ret_benchmark.data.build import build_data
from ret_benchmark.modeling import build_model
from ret_benchmark.utils.checkpoint import Checkpointer
from ret_benchmark.utils.feat_extractor import feat_extractor
from ret_benchmark.modeling.backbone.bninception import BNInception

# =============================================================================
# 1. 辅助函数和类（从您的 rerank.json 生成脚本中复制）
# =============================================================================
CUB_DATASET_ROOT = 'resource/datasets/CUB_200_2011/'

def load_model(weights_path, device):
    """构建模型并加载训练好的权重"""
    print("正在构建模型...")
    # 1. 构建骨干网络
    backbone = BNInception()
    
    # 2. 构建头部
    # 原项目的 LinearNorm 依赖 cfg 对象，我们创建一个功能相同的简化版
    class SimpleLinearNorm(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.fc = torch.nn.Linear(in_channels, out_channels)
        
        def forward(self, x):
            # BNInception 的输出是 [batch, 1024, 1, 1] 的特征图
            # 需要先展平
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            # L2 归一化
            return torch.nn.functional.normalize(x, p=2, dim=1)

    # BNInception 输出 1024 维特征, Head 输出 512 维
    head = SimpleLinearNorm(in_channels=1024, out_channels=512)
    
    # 3. 组合成完整模型
    full_model = torch.nn.Sequential(OrderedDict([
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

def get_dataset_info(file_list_path, dataset_root):
    """读取 train.txt 文件，返回图片路径和标签列表"""
    img_paths = []
    labels = []
    with open(file_list_path, 'r') as f:
        for line in f:
            path, label = re.split(r',| ', line.strip())
            # 直接构建绝对路径
            img_paths.append(os.path.abspath(os.path.join(dataset_root, path)))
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
    
# =============================================================================
# 2. 核心逻辑函数
# =============================================================================

def find_similar_images(anchor_image_path, top_k, all_image_paths, all_image_labels, all_feats, root_path):
    """
    Finds the top_k most similar images to the anchor image.
    Args:
        anchor_image_path (str): The relative file path of the anchor image.
        top_k (int): The number of similar images to retrieve.
        all_image_paths (list): A list of all relative image paths in the dataset.
        all_image_labels (list): A list of all image labels in the dataset.
        all_feats (np.ndarray): A 2D numpy array of feature vectors for all images.
        root_path (str): The root path to convert relative paths to absolute.
    Returns:
        tuple: A tuple containing the anchor absolute path, top-k absolute paths, and the first golden position.
    """
    try:
        anchor_idx = all_image_paths.index(anchor_image_path)
    except ValueError:
        print(f"警告：找不到锚点图像 {anchor_image_path}。")
        return None, None, None

    anchor_label = all_image_labels[anchor_idx]
    anchor_feat = all_feats[anchor_idx]

    # 计算余弦相似度。由于特征向量已L2归一化，点积即为余弦相似度。
    sim_scores = np.dot(all_feats, anchor_feat.T)
    
    # 对相似度进行排序，并获取排序后的索引
    sorted_indices = np.argsort(sim_scores)[::-1]
    
    # 排除锚点图像本身
    sorted_indices = sorted_indices[sorted_indices != anchor_idx]
    
    # 获取top_k个最相似的图像索引
    top_k_indices = sorted_indices[:top_k]
    
    # 准备结果
    top_k_paths_relative = [all_image_paths[i] for i in top_k_indices]
    top_k_labels = [all_image_labels[i] for i in top_k_indices]
    
    golden_position = -1
    # 遍历 top-32 列表，找到第一个同类图片的位置
    for i, label in enumerate(top_k_labels):
        if label == anchor_label:
            golden_position = i + 1  # 位置从1开始计数
            break
    
    # 转换为绝对路径
    anchor_abs_path = os.path.join(root_path, anchor_image_path)
    top_k_paths_abs = [os.path.join(root_path, p) for p in top_k_paths_relative]
    
    return anchor_abs_path, top_k_paths_abs, golden_position

def main():
    # 1. 设置文件路径和配置
    TRAIN_IMG_SOURCE = os.path.join(CUB_DATASET_ROOT, 'train.txt')
    WEIGHTS_PATH = '/root/autodl-tmp/research-ms-loss/output/best_model.pth'
    RERANK_JSON_PATH = 'rerank_train.json'
    OUTPUT_JSON_PATH = 'new_top32_results.json'

    # 获取 CUB 数据集绝对路径的公共前缀
    CUB_ROOT_ABS = os.path.abspath(CUB_DATASET_ROOT)
    
    print("加载配置...")
    cfg.merge_from_file('configs/example.yaml')
    
    # 2. 加载数据集和模型
    print("加载数据集信息...")
    # 使用自定义函数来加载数据，因为项目自带的 BaseDataSet 仅适用于训练
    all_image_paths_abs, all_image_labels = get_dataset_info(TRAIN_IMG_SOURCE, CUB_ROOT_ABS)
    # 将绝对路径转换为相对路径，用于在路径列表中进行搜索
    all_image_paths_relative = [os.path.relpath(p, CUB_ROOT_ABS) for p in all_image_paths_abs]

    print("构建模型并加载权重...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(WEIGHTS_PATH, device)
    
    # 3. 提取所有图像的特征
    print("提取所有训练图像的特征...")
    transforms = get_transforms()
    dataset = SimpleImageDataset(all_image_paths_abs, transforms)
    data_loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)
    all_feats = []
    model.eval()
    with torch.no_grad():
        for batch_tensor in tqdm(data_loader, desc="正在提取特征"):
            batch_tensor = batch_tensor.to(device)
            batch_feats = model(batch_tensor).cpu().numpy()
            all_feats.append(batch_feats)
    all_feats = np.vstack(all_feats)

    # 验证特征数量和路径数量是否匹配
    if len(all_feats) != len(all_image_paths_relative):
        print(f"警告：特征数量({len(all_feats)})与路径数量({len(all_image_paths_relative)})不匹配。已调整为匹配数量。")
        min_len = min(len(all_feats), len(all_image_paths_relative), len(all_image_labels))
        all_feats = all_feats[:min_len]
        all_image_paths_relative = all_image_paths_relative[:min_len]
        all_image_labels = all_image_labels[:min_len]
        
    print("\n--- 调试信息 ---")
    print(f"CUB数据集绝对根路径: {CUB_ROOT_ABS}")
    print(f"BaseDataSet中的第一个图片相对路径: {all_image_paths_relative[0]}")
    print(f"数据集中总共有 {len(all_image_paths_relative)} 张图片")
    print("--- 调试信息结束 ---\n")

    # 4. 读取锚点列表
    print("读取 rerank_train.json 文件...")
    if not os.path.exists(RERANK_JSON_PATH):
        print(f"警告：找不到 {RERANK_JSON_PATH} 文件。使用模拟数据进行演示。")
        rerank_data = [
            {"anchor": os.path.join(CUB_ROOT_ABS, "images/001.Black_footed_Albatross/Black_Footed_Albatross_0001_796122.jpg")},
            {"anchor": os.path.join(CUB_ROOT_ABS, "images/002.Laysan_Albatross/Laysan_Albatross_0021_727394.jpg")}
        ]
    else:
        with open(RERANK_JSON_PATH, 'r') as f:
            rerank_data = json.load(f)

    # 5. 执行搜索并生成结果
    all_results = []
    top_k = 32
    
    for item in tqdm(rerank_data, desc="正在处理锚点"):
        # 提取绝对路径
        anchor_abs_path = item["anchor"]
        
        # 将绝对路径转换为相对路径
        try:
            anchor_path_relative = os.path.relpath(anchor_abs_path, CUB_ROOT_ABS).replace('\\', '/')
        except ValueError:
            print(f"警告：锚点路径格式不正确，跳过: {anchor_abs_path}")
            continue
        
        anchor_path, top_k_paths, golden_position = find_similar_images(
            anchor_path_relative,
            top_k,
            all_image_paths_relative,
            all_image_labels,
            all_feats,
            CUB_ROOT_ABS
        )
        
        if anchor_path:
            result = {
                "anchor": anchor_path,
                "top32": top_k_paths,
                "golden_position": golden_position
            }
            all_results.append(result)

    # 6. 将结果保存到JSON文件
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=4)
    
    print(f"\n处理完成！")
    print(f"结果已成功保存到文件: {OUTPUT_JSON_PATH}")
    print(f"总共处理了 {len(all_results)} 个锚点。")

if __name__ == "__main__":
    main()


