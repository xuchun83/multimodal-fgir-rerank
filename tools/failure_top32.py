import json
import os

def filter_failed_results(input_file, output_file):
    """
    读取 top32_results.json 文件，筛选 golden_position 不为 1 的记录，
    并将结果保存到 failure_top32.json 文件中。
    """
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}。请先运行 top32.py 生成结果。")
        return

    print(f"正在读取文件: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 筛选 golden_position 不为 1 的记录
    failed_results = [item for item in data if item.get("golden_position") != 1]

    if not failed_results:
        print("所有 golden_position 都为 1，没有失败的记录。")
        return

    print(f"找到 {len(failed_results)} 个失败的记录。")
    
    # 将失败的记录保存到新的 JSON 文件
    print(f"正在将结果保存到文件: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(failed_results, f, ensure_ascii=False, indent=4)
        
    print("保存成功！")
    print(f"请检查 {output_file} 文件以查看失败的记录。")

if __name__ == "__main__":
    # 定义输入和输出文件路径
    INPUT_JSON_PATH = os.path.join("tools", "top32_results.json")
    OUTPUT_JSON_PATH = os.path.join("tools", "failure_top32.json")
    
    filter_failed_results(INPUT_JSON_PATH, OUTPUT_JSON_PATH)
