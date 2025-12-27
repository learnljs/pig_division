import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T
import os
import yaml
from utils.model_utils import load_model
from utils.visualization import draw_predictions


class PigPersonAnnotator:
    def __init__(self, model_path, config_path='config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = load_model(model_path, self.device)

        self.transform = T.Compose([T.ToTensor()])
        self.classes = self.config['data']['classes']
        self.confidence_threshold = self.config['inference']['confidence_threshold']

    def predict(self, image_path):
        """对单张图片进行预测"""
        # 读取图片
        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        # 转换为tensor
        image_tensor = self.transform(image).to(self.device)

        # 预测
        with torch.no_grad():
            predictions = self.model([image_tensor])[0]

        # 过滤低置信度的预测
        boxes = predictions['boxes'][predictions['scores'] > self.confidence_threshold]
        labels = predictions['labels'][predictions['scores'] > self.confidence_threshold]
        scores = predictions['scores'][predictions['scores'] > self.confidence_threshold]

        # 转换为COCO格式的标注
        coco_annotations = self._convert_to_coco_format(
            boxes.cpu().numpy(),
            labels.cpu().numpy(),
            scores.cpu().numpy(),
            image_path,
            original_size
        )

        return coco_annotations, boxes, labels, scores

    def _convert_to_coco_format(self, boxes, labels, scores, image_path, image_size):
        """将预测结果转换为COCO标注格式"""
        annotations = []

        image_info = {
            'file_name': os.path.basename(image_path),
            'width': image_size[0],
            'height': image_size[1]
        }

        for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            # 转换边界框格式 [xmin, ymin, xmax, ymax] -> [x, y, width, height]
            x, y, xmax, ymax = box
            width = xmax - x
            height = ymax - y

            annotation = {
                'id': i + 1,
                'image_id': 1,
                'category_id': int(label),
                'category_name': self.classes[int(label)],
                'bbox': [float(x), float(y), float(width), float(height)],
                'area': float(width * height),
                'score': float(score),
                'iscrowd': 0
            }
            annotations.append(annotation)

        return {
            'image_info': image_info,
            'annotations': annotations
        }

    def visualize(self, image_path, output_path=None):
        """可视化预测结果"""
        # 进行预测
        coco_result, boxes, labels, scores = self.predict(image_path)

        # 读取原始图片
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 绘制预测框
        result_image = draw_predictions(
            image,
            boxes.cpu().numpy(),
            labels.cpu().numpy(),
            scores.cpu().numpy(),
            self.classes
        )

        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))

        return result_image, coco_result

    def batch_predict(self, image_dir, output_dir):
        """批量预测"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        image_files = [f for f in os.listdir(image_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        all_results = []

        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            output_path = os.path.join(output_dir, f'annotated_{image_file}')

            # 预测并可视化
            _, coco_result = self.visualize(image_path, output_path)
            all_results.append(coco_result)

        return all_results