# test_fix.py
import sys

sys.path.append('.')
from utils.coco_utils import CocoDataset, get_transform
import os

# 测试数据集
print("测试数据集创建...")
train_dir = r"D:\study\大三上\深度学习\PIG.v1i.coco-segmentation\train"
train_annotation = os.path.join(train_dir, '_annotations.coco.json')

dataset = CocoDataset(train_dir, train_annotation, get_transform(train=False))
print(f"数据集大小: {len(dataset)}")

# 检查前几个样本
print("\n检查前3个样本:")
for i in range(min(3, len(dataset))):
    img, target = dataset[i]
    print(f"样本 {i}:")
    print(f"  标签: {target['labels'].tolist()}")
    print(f"  标签值范围: {target['labels'].min().item()} - {target['labels'].max().item()}")
    print(f"  边界框数量: {len(target['boxes'])}")

    # 验证标签
    if target['labels'].max().item() > 2:
        print(f"  ✗ 错误: 标签值 {target['labels'].max().item()} > 2!")
    else:
        print(f"  ✓ 标签值在有效范围内")

# 统计所有样本的标签分布
print("\n统计所有样本的标签分布:")
label_counts = {0: 0, 1: 0, 2: 0}
for i in range(min(100, len(dataset))):  # 只检查前100个样本
    img, target = dataset[i]
    for label in target['labels'].tolist():
        if label in label_counts:
            label_counts[label] += 1

print(f"标签分布: {label_counts}")
print(f"0 (background): {label_counts[0]} 个")
print(f"1 (pig): {label_counts[1]} 个")
print(f"2 (person): {label_counts[2]} 个")