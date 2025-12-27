import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
import torchvision.transforms as T


def create_model(num_classes=3, pretrained=True):
    # 加载预训练的ResNet50主干网络
    backbone = torchvision.models.resnet50(pretrained=True)

    # 移除最后的全连接层和平均池化层
    backbone = torch.nn.Sequential(*list(backbone.children())[:-2])
    backbone.out_channels = 2048

    # 定义RPN的anchor生成器
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    # 定义ROI池化层
    roi_pooler = torchvision.ops.MultiScaleRoIAlign(
        featmap_names=['0'],
        output_size=7,
        sampling_ratio=2
    )

    # 创建Faster R-CNN模型
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        min_size=800,
        max_size=1333
    )

    return model


def save_model(model, path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': model.roi_heads.box_predictor.cls_score.out_features
    }, path)


def load_model(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device)
    num_classes = checkpoint['classes']
    model = create_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model