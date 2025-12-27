import torch
from utils.model_utils import load_model
from predict import PigPersonAnnotator

# 加载模型
model = load_model('models/best_model.pth', device='cpu')
print('✅ 模型加载成功')

# 或者使用PigPersonAnnotator
annotator = PigPersonAnnotator('models/best_model.pth')
print('✅ 标注器创建成功')

# 测试单张图片
import os

test_dir = 'D:/study/大三上/深度学习/PIG.v1i.coco-segmentation/test'
test_images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
if test_images:
    test_image = os.path.join(test_dir, test_images[0])
    print(f'测试图片: {test_image}')

    # 进行预测
    result, boxes, labels, scores = annotator.predict(test_image)
    print(f'检测到 {len(boxes)} 个目标')
    for i, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        print(f'  目标{i + 1}: {annotator.classes[label]}, 置信度: {score:.2f}')
else:
    print('⚠ 测试目录中没有图片')