import json
import random
import os

# --- 配置 ---
# 输入文件路径
INPUT_FILE = "tools/top32_results.json"
# 输出文件路径 (建议使用新名称以区分)
OUTPUT_FILE = "tools/vs/100.stratified.test.json"

# --- 分层抽样配置 ---
# 第1层：golden_position 为 1 的样本数量
NUM_SAMPLES_POS_1 = 25
# 第2层：golden_position 不为 1 (但有效) 的样本数量
NUM_SAMPLES_POS_GT_1 = 75


def create_stratified_sample_with_id(input_path, output_path, size_pos_1, size_pos_gt_1):
    """
    从一个大的JSON文件中进行分层抽样，为样本添加ID，并保存为新的JSON文件。
    """
    print(f"--- 开始分层抽样 ---")
    print(f"输入文件: {input_path}")

    # 1. 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 输入文件不存在 -> {input_path}")
        return

    # 2. 读取完整的JSON数据
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        print(f"成功读取 {len(all_data)} 条总数据。")
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        return
        
    if not isinstance(all_data, list):
        print("错误: JSON文件的顶层结构必须是一个列表 [...]。")
        return

    # ======================================================
    # == 核心修改：将数据按 golden_position 分成两组 ==
    # ======================================================
    print("正在按 'golden_position' 对数据进行分组...")
    
    # 组1: golden_position == 1
    pos_1_data = [item for item in all_data if item.get("golden_position") == 1]
    
    # 组2: golden_position > 1 (不等于1，也不等于-1)
    pos_gt_1_data = [item for item in all_data if item.get("golden_position", -1) > 1]
    
    print(f"分组完成: 'pos=1' 组有 {len(pos_1_data)} 条, 'pos>1' 组有 {len(pos_gt_1_data)} 条。")

    # 3. 从【第1组】中随机抽取样本
    if len(pos_1_data) < size_pos_1:
        print(f"警告: 'pos=1' 组的数据量 ({len(pos_1_data)}) 小于目标数量 ({size_pos_1})。将使用所有可用数据。")
        samples_pos_1 = pos_1_data
    else:
        samples_pos_1 = random.sample(pos_1_data, size_pos_1)
    
    # 4. 从【第2组】中随机抽取样本
    if len(pos_gt_1_data) < size_pos_gt_1:
        print(f"警告: 'pos>1' 组的数据量 ({len(pos_gt_1_data)}) 小于目标数量 ({size_pos_gt_1})。将使用所有可用数据。")
        samples_pos_gt_1 = pos_gt_1_data
    else:
        samples_pos_gt_1 = random.sample(pos_gt_1_data, size_pos_gt_1)

    # 5. 合并并随机打乱顺序
    print(f"合并抽样结果: {len(samples_pos_1)} 条 (pos=1) + {len(samples_pos_gt_1)} 条 (pos>1)。")
    final_samples = samples_pos_1 + samples_pos_gt_1
    print("正在打乱合并后的样本顺序...")
    random.shuffle(final_samples)

    # 6. 为最终的样本列表添加ID
    print("正在为最终样本添加ID...")
    for index, item in enumerate(final_samples):
        item['id'] = index + 1
    print(f"已为 {len(final_samples)} 条样本成功添加ID。")

    # 7. 将抽取的样本写入新文件
    try:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_samples, f, ensure_ascii=False, indent=4)
        print(f"成功！已将 {len(final_samples)} 条分层抽样样本写入到: {output_path}")
    except Exception as e:
        print(f"写入文件时发生错误: {e}")


if __name__ == "__main__":
    create_stratified_sample_with_id(INPUT_FILE, OUTPUT_FILE, NUM_SAMPLES_POS_1, NUM_SAMPLES_POS_GT_1)