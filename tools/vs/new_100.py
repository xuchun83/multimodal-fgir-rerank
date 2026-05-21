import json
import random
import os

# --- 配置 ---
# 修改1：更新输入文件路径
# INPUT_FILE = "tools/top32_results_with_id.json"
INPUT_FILE = "/mnt/f70f6709-366e-49a0-861f-497645d98975/retrieval/research-ms-loss/tools/top32_results_with_id.json"
# 建议使用新名称以区分本次的抽样规则
OUTPUT_FILE = "tools/vs/new_100.json"

# --- 新的分层抽样配置 ---
# 第1层：golden_position < 16 的样本数量
NUM_SAMPLES_LT_16 = 50
# 第2层：golden_position > 16 的样本数量
NUM_SAMPLES_GT_16 = 50


def create_stratified_sample_final(input_path, output_path, size_lt_16, size_gt_16):
    """
    从一个大的JSON文件中进行分层抽样，保留原始ID，并保存为新的JSON文件。
    分层规则: golden_position < 16 vs > 16。
    """
    print(f"--- 开始按新规则进行分层抽样 ---")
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
    # == 核心修改3：按 golden_position < 16 和 > 16 将数据分组 ==
    # ======================================================
    print("正在按 'golden_position' < 16 和 > 16 对数据进行分组...")
    
    # 组1: 1 <= golden_position < 16
    group_lt_16 = [item for item in all_data if 1 <= item.get("golden_position", -1) < 16]
    
    # 组2: golden_position > 16
    group_gt_16 = [item for item in all_data if item.get("golden_position", -1) > 16]
    
    print(f"分组完成: 'pos < 16' 组有 {len(group_lt_16)} 条, 'pos > 16' 组有 {len(group_gt_16)} 条。")
    print("(注意: golden_position 等于 -1 或 16 的数据已被排除)")

    # 3. 从【第1组】中随机抽取样本
    if len(group_lt_16) < size_lt_16:
        print(f"警告: 'pos < 16' 组的数据量 ({len(group_lt_16)}) 小于目标数量 ({size_lt_16})。将使用所有可用数据。")
        samples_lt_16 = group_lt_16
    else:
        samples_lt_16 = random.sample(group_lt_16, size_lt_16)
    
    # 4. 从【第2组】中随机抽取样本
    if len(group_gt_16) < size_gt_16:
        print(f"警告: 'pos > 16' 组的数据量 ({len(group_gt_16)}) 小于目标数量 ({size_gt_16})。将使用所有可用数据。")
        samples_gt_16 = group_gt_16
    else:
        samples_gt_16 = random.sample(group_gt_16, size_gt_16)

    # 5. 合并并随机打乱顺序
    print(f"合并抽样结果: {len(samples_lt_16)} 条 (pos < 16) + {len(samples_gt_16)} 条 (pos > 16)。")
    final_samples = samples_lt_16 + samples_gt_16
    print("正在打乱合并后的样本顺序...")
    random.shuffle(final_samples)

    # ======================================================
    # == 核心修改2：移除ID生成步骤，以保留原始ID ==
    # ======================================================
    print("保留样本中的原始ID，不再生成新ID。")

    # 6. 将抽取的样本写入新文件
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
    create_stratified_sample_final(INPUT_FILE, OUTPUT_FILE, NUM_SAMPLES_LT_16, NUM_SAMPLES_GT_16)