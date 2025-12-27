# debug_fix.py
import json
import os

# 分析你的COCO文件
annotation_file = "D:/study/大三上/深度学习/PIG.v1i.coco-segmentation/train/_annotations.coco.json"

with open(annotation_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

print("=== COCO文件分析 ===")
print(f"图片数量: {len(data['images'])}")
print(f"标注数量: {len(data['annotations'])}")
print("\n类别定义:")
for cat in data['categories']:
    print(f"  id={cat['id']}, name='{cat['name']}', supercategory='{cat['supercategory']}'")

print("\n标注中的类别ID分布:")
cat_ids_in_annotations = []
for ann in data['annotations']:
    cat_ids_in_annotations.append(ann['category_id'])

from collections import Counter
cat_counter = Counter(cat_ids_in_annotations)
for cat_id, count in cat_counter.items():
    print(f"  类别ID {cat_id}: {count} 个标注")

print("\n建议的类别映射:")
# 找到实际使用的类别
used_cat_ids = set(cat_ids_in_annotations)
print(f"实际使用的类别ID: {sorted(used_cat_ids)}")

# 创建映射
mapping = {}
for i, cat_id in enumerate(sorted(used_cat_ids)):
    mapping[cat_id] = i + 1  # +1 因为0是background
    print(f"  COCO ID {cat_id} -> 模型标签 {mapping[cat_id]}")

# 检查前几个标注
print("\n前5个标注示例:")
for i, ann in enumerate(data['annotations'][:5]):
    print(f"  标注{i}: 图片ID={ann['image_id']}, 类别ID={ann['category_id']}, 边界框={ann['bbox']}")