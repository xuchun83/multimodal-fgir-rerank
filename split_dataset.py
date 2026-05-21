# split_dataset.py
import json
import random
from sklearn.model_selection import train_test_split

INPUT_FILE = './rerank_finetune_dataset.json'
TRAIN_FILE = './rerank_train.json'
EVAL_FILE = './rerank_eval.json'
TEST_SIZE = 0.2 # 划分10%的数据作为验证集
RANDOM_STATE = 42

print(f"正在从 {INPUT_FILE} 读取数据...")
with open(INPUT_FILE, 'r') as f:
    data = json.load(f)

train_data, eval_data = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE)

print(f"数据集划分完毕:")
print(f" - 训练集样本数: {len(train_data)}")
print(f" - 验证集样本数: {len(eval_data)}")

with open(TRAIN_FILE, 'w') as f:
    json.dump(train_data, f, indent=4)
print(f"训练集已保存到: {TRAIN_FILE}")

with open(EVAL_FILE, 'w') as f:
    json.dump(eval_data, f, indent=4)
print(f"验证集已保存到: {EVAL_FILE}")