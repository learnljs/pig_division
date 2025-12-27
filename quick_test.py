# quick_test.py - 快速测试训练流程
import torch
import torch.utils.data
from torch.utils.data import DataLoader
import torch.optim as optim
import os
import yaml
from tqdm import tqdm
import sys

sys.path.append('.')
from utils.coco_utils import CocoDataset, get_transform
from utils.model_utils import create_model


def collate_fn(batch):
    return tuple(zip(*batch))


def quick_train_test():
    print("=" * 60)
    print("🐷 猪和人检测模型 - 快速测试")
    print("=" * 60)

    # 1. 读取配置
    print("\n1️⃣ 读取配置文件...")
    try:
        # 尝试多种编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
        config = None
        for enc in encodings:
            try:
                with open('config.yaml', 'r', encoding=enc) as f:
                    config = yaml.safe_load(f)
                print(f"   ✓ 使用 {enc} 编码读取成功")
                break
            except:
                continue

        if config is None:
            print("   ✗ 无法读取config.yaml，使用默认配置")
            config = {
                'data': {
                    'root_dir': 'D:/study/大三上/深度学习/PIG.v1i.coco-segmentation',
                    'train_dir': 'train'
                },
                'training': {'batch_size': 2}
            }
    except Exception as e:
        print(f"   ✗ 读取配置失败: {e}")
        return

    # 2. 准备数据
    print("\n2️⃣ 准备训练数据...")
    data_config = config['data']
    train_dir = os.path.join(data_config['root_dir'], data_config['train_dir'])
    train_annotation = os.path.join(train_dir, '_annotations.coco.json')

    print(f"   训练目录: {train_dir}")
    print(f"   标注文件: {train_annotation}")

    if not os.path.exists(train_annotation):
        print("   ✗ 标注文件不存在，查找替代文件...")
        files = [f for f in os.listdir(train_dir) if f.endswith('.json')]
        if files:
            train_annotation = os.path.join(train_dir, files[0])
            print(f"   使用替代文件: {files[0]}")
        else:
            print("   ✗ 找不到任何JSON文件")
            return

    # 3. 创建数据集
    print("\n3️⃣ 创建数据集...")
    try:
        train_dataset = CocoDataset(train_dir, train_annotation, get_transform(train=True))
        print(f"   ✓ 数据集创建成功")
        print(f"   图片数量: {len(train_dataset)}")

        # 测试第一个样本
        if len(train_dataset) > 0:
            img, target = train_dataset[0]
            print(f"   第一个样本:")
            print(f"     - 标签: {target['labels'].tolist()}")
            print(f"     - 边界框: {len(target['boxes'])} 个")
            print(f"     - 标签范围: {target['labels'].min().item()}-{target['labels'].max().item()}")

            if target['labels'].max().item() <= 2:
                print(f"     ✓ 标签值正常")
            else:
                print(f"     ✗ 标签值异常: {target['labels'].max().item()} > 2")
                return
    except Exception as e:
        print(f"   ✗ 数据集创建失败: {e}")
        return

    # 4. 创建数据加载器
    print("\n4️⃣ 创建数据加载器...")
    batch_size = min(config['training'].get('batch_size', 2), 2)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )
    print(f"   ✓ 数据加载器创建成功")
    print(f"   Batch size: {batch_size}")
    print(f"   总批次数: {len(train_loader)}")

    # 5. 创建模型
    print("\n5️⃣ 创建模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")

    try:
        model = create_model(num_classes=3, pretrained=True)
        model.to(device)
        model.train()
        print(f"   ✓ 模型创建成功")
        print(f"   模型结构: Faster R-CNN with ResNet50-FPN")

        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   总参数量: {total_params:,}")
        print(f"   可训练参数量: {trainable_params:,}")
    except Exception as e:
        print(f"   ✗ 模型创建失败: {e}")
        return

    # 6. 设置优化器
    print("\n6️⃣ 设置优化器...")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    print(f"   ✓ 优化器: SGD")
    print(f"   学习率: 0.005, Momentum: 0.9")

    # 7. 训练一个批次测试
    print("\n" + "=" * 60)
    print("🔥 开始测试训练（1个epoch）...")
    print("=" * 60)

    total_loss = 0
    num_batches = min(5, len(train_loader))  # 只测试前5个批次

    progress_bar = tqdm(enumerate(train_loader), total=num_batches, desc="训练进度")

    for batch_idx, (images, targets) in progress_bar:
        if batch_idx >= num_batches:
            break

        # 移动到设备
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # 前向传播
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        # 记录损失
        total_loss += losses.item()

        # 显示详细损失
        loss_details = {k: f"{v.item():.4f}" for k, v in loss_dict.items()}
        progress_bar.set_postfix({
            'batch': batch_idx + 1,
            'total_loss': f"{losses.item():.4f}",
            **loss_details
        })

    # 8. 输出结果
    print("\n" + "=" * 60)
    print("📊 测试结果总结")
    print("=" * 60)
    print(f"✅ 所有组件测试通过!")
    print(f"\n📈 训练统计:")
    print(f"   - 训练批次: {num_batches}")
    print(f"   - 平均损失: {total_loss / num_batches:.4f}")
    print(f"   - 总损失: {total_loss:.4f}")

    print(f"\n🎯 下一步:")
    print(f"   1. 如果看到损失值在下降，说明训练正常")
    print(f"   2. 可以运行完整训练: python train.py")
    print(f"   3. 训练完成后运行: python app.py 启动Web应用")

    print(f"\n💡 提示:")
    print(f"   - 正常训练时，损失应该逐渐下降")
    print(f"   - 如果损失为0或NaN，可能是数据有问题")
    print(f"   - 完整训练需要10-20个epoch")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    quick_train_test()