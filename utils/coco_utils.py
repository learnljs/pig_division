import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import cv2
import numpy as np
from pycocotools.coco import COCO


class CocoDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms

        # 直接使用pycocotools，它更可靠
        self.coco = COCO(annotation_file)
        self.image_ids = list(self.coco.imgs.keys())

        # 过滤掉没有标注的图片
        self.image_ids = [img_id for img_id in self.image_ids
                          if len(self.coco.getAnnIds(imgIds=img_id)) > 0]

        print(f"数据集大小: {len(self.image_ids)} 张图片")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]

        # 处理文件名
        file_name = image_info['file_name']
        image_path = os.path.join(self.root_dir, file_name)

        # 如果文件不存在，尝试移除.roboflow后缀
        if not os.path.exists(image_path) and '.rf.' in file_name:
            alt_name = file_name.split('.rf.')[0] + '.jpg'
            alt_path = os.path.join(self.root_dir, alt_name)
            if os.path.exists(alt_path):
                image_path = alt_path
                print(f"使用替代文件: {alt_name}")

        # 加载图片
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"无法加载图片 {image_path}: {e}")
            # 创建空白图片
            image = Image.new('RGB', (640, 640), color='white')

        # 获取标注
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)

        # 准备目标
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            # 边界框 [xmin, ymin, width, height] -> [xmin, ymin, xmax, ymax]
            x, y, w, h = ann['bbox']

            # 确保边界框有效
            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h])

                # 关键修复：根据debug_fix.py的分析结果
                # 你的COCO数据中：
                # - category_id=2 是 pig (9663个标注)
                # - category_id=1 是 person (4个标注)
                # 模型需要：
                # - 0 = background
                # - 1 = pig
                # - 2 = person

                if ann['category_id'] == 2:  # COCO中的pig
                    labels.append(1)  # 模型中的pig
                elif ann['category_id'] == 1:  # COCO中的person
                    labels.append(2)  # 模型中的person
                else:
                    # 理论上不应该有其他ID，但以防万一
                    print(f"警告：未知类别ID {ann['category_id']}，映射为background")
                    labels.append(0)

                areas.append(ann['area'])
                iscrowd.append(ann.get('iscrowd', 0))

        # 如果没有有效标注，创建虚拟标注
        if len(boxes) == 0:
            print(f"图片 {file_name} 无有效标注，使用虚拟标注")
            boxes = [[10, 10, 100, 100]]
            labels = [1]  # pig
            areas = [8100]
            iscrowd = [0]

        # 验证标签范围
        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        if labels_tensor.max() > 2:
            print(f"错误：标签值 {labels_tensor.max().item()} > 2")
            # 修正为有效值
            labels = [min(label, 2) for label in labels]

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        image_id_tensor = torch.tensor([image_id])

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id_tensor,
            "area": areas,
            "iscrowd": iscrowd
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target


def get_transform(train=True):
    transforms = []
    transforms.append(T.ToTensor())
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    return T.Compose(transforms)