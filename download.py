# download_model.py
from modelscope import snapshot_download
import os

# 指定新的模型ID和您想保存的本地路径
model_id = 'Qwen/Qwen2.5-VL-7B-Instruct'
local_model_dir = './Qwen2.5-VL-7B-Instruct' 

if not os.path.exists(local_model_dir):
    os.makedirs(local_model_dir)

print(f"开始从 ModelScope 下载模型: {model_id}")
print(f"将保存到本地路径: {local_model_dir}")

# 执行下载
snapshot_download(model_id, cache_dir=local_model_dir)

print("模型下载完成！")