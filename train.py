import torch
import torch.utils.data
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import os
import yaml
from tqdm import tqdm
import sys

# 添加当前目录到路径
sys.path.append('.')
from utils.coco_utils import CocoDataset, get_transform
from utils.model_utils import create_model, save_model


def collate_fn(batch):
    return tuple(zip(*batch))


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0

    progress_bar = tqdm(data_loader, desc=f'Epoch {epoch}')
    for batch_idx, (images, targets) in enumerate(progress_bar):
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # 前向传播计算损失
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # 反向传播
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()

        # 显示当前损失
        current_loss = losses.item()
        progress_bar.set_postfix({
            'loss': f'{current_loss:.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
        })

    return total_loss / len(data_loader)


def validate_loss(model, data_loader, device):
    """计算验证损失（使用train模式计算损失，但不更新参数）"""
    model.train()  # 重要：使用train模式才能计算损失
    total_loss = 0
    num_batches = 0

    with torch.no_grad():  # 不计算梯度
        progress_bar = tqdm(data_loader, desc='验证损失')
        for batch_idx, (images, targets) in enumerate(progress_bar):
            try:
                images = [image.to(device) for image in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                # 前向传播计算损失
                loss_dict = model(images, targets)

                # 确保返回的是损失字典
                if isinstance(loss_dict, dict):
                    losses = sum(loss for loss in loss_dict.values())
                    total_loss += losses.item()
                    num_batches += 1

                    # 显示当前批次损失
                    progress_bar.set_postfix({
                        'batch': batch_idx + 1,
                        'loss': f'{losses.item():.4f}'
                    })
                else:
                    print(f"⚠ 批次 {batch_idx + 1}: 模型返回非字典类型: {type(loss_dict)}")
                    continue

            except Exception as e:
                print(f"⚠ 批次 {batch_idx + 1} 验证时出错: {e}")
                continue

    # 防止除以零
    if num_batches == 0:
        print("⚠ 验证集没有有效批次")
        return float('inf')

    return total_loss / num_batches


def main():
    print("=" * 60)
    print("🐷 猪和人检测模型 - 训练开始")
    print("=" * 60)

    # 1. 读取配置文件
    print("\n1️⃣ 读取配置文件...")
    config = None
    encodings_to_try = ['utf-8', 'gbk', 'gb2312', 'latin1', 'utf-16']

    for encoding in encodings_to_try:
        try:
            with open('config.yaml', 'r', encoding=encoding) as f:
                config = yaml.safe_load(f)
            print(f"   ✓ 使用 {encoding} 编码读取成功")
            break
        except UnicodeDecodeError:
            continue
        except Exception:
            continue

    if config is None:
        print("   ✗ 无法读取config.yaml，使用默认配置")
        config = {
            'model': {'num_classes': 3, 'pretrained': True},
            'data': {
                'root_dir': 'D:/study/大三上/深度学习/PIG.v1i.coco-segmentation',
                'train_dir': 'train',
                'valid_dir': 'valid',
                'test_dir': 'test'
            },
            'training': {
                'batch_size': 2,
                'num_epochs': 10,
                'learning_rate': 0.005,
                'momentum': 0.9,
                'weight_decay': 0.0005,
                'step_size': 3,
                'gamma': 0.1
            }
        }

    # 2. 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")

    # 3. 准备数据路径
    data_config = config['data']
    root_dir = data_config['root_dir']

    # 处理中文路径
    if '\\' in root_dir:
        root_dir = root_dir.replace('\\', '/')

    train_dir = os.path.join(root_dir, data_config['train_dir'])
    valid_dir = os.path.join(root_dir, data_config['valid_dir'])

    print(f"   训练目录: {train_dir}")
    print(f"   验证目录: {valid_dir}")

    # 4. 检查文件是否存在
    train_annotation = os.path.join(train_dir, '_annotations.coco.json')
    valid_annotation = os.path.join(valid_dir, '_annotations.coco.json')

    if not os.path.exists(train_annotation):
        print(f"   ⚠ 训练标注文件不存在: {train_annotation}")
        possible_files = [f for f in os.listdir(train_dir) if f.endswith('.json')]
        if possible_files:
            train_annotation = os.path.join(train_dir, possible_files[0])
            print(f"   使用替代文件: {possible_files[0]}")
        else:
            print("   ✗ 找不到任何JSON文件，退出")
            return

    # 5. 创建数据集
    print("\n2️⃣ 创建数据集...")
    try:
        train_dataset = CocoDataset(
            train_dir,
            train_annotation,
            transforms=get_transform(train=True)
        )
        print(f"   ✓ 训练集创建成功，大小: {len(train_dataset)} 张图片")
    except Exception as e:
        print(f"   ✗ 训练集创建失败: {e}")
        return

    # 6. 检查样本
    if len(train_dataset) > 0:
        try:
            sample_img, sample_target = train_dataset[0]
            print(f"\n   样本检查:")
            print(f"     标签值: {sample_target['labels'].tolist()}")
            print(f"     标签范围: {sample_target['labels'].min().item()}-{sample_target['labels'].max().item()}")
            print(f"     边界框数量: {len(sample_target['boxes'])}")

            if sample_target['labels'].max().item() > 2:
                print(f"   ✗ 错误：标签值 {sample_target['labels'].max().item()} > 2")
                return
            else:
                print(f"   ✓ 标签值在有效范围内 (0-2)")
        except Exception as e:
            print(f"   样本检查出错: {e}")

    # 7. 创建验证集（如果有）
    valid_dataset = None
    if os.path.exists(valid_dir) and os.path.exists(valid_annotation):
        try:
            valid_dataset = CocoDataset(
                valid_dir,
                valid_annotation,
                transforms=get_transform(train=False)
            )
            print(f"   ✓ 验证集创建成功，大小: {len(valid_dataset)} 张图片")
        except:
            print("   ⚠ 验证集创建失败，将使用训练集进行验证")
            valid_dataset = train_dataset
    else:
        print("   ⚠ 验证目录不存在，将使用训练集进行验证")
        valid_dataset = train_dataset

    # 8. 创建数据加载器
    print("\n3️⃣ 创建数据加载器...")
    batch_size = min(config['training']['batch_size'], 4)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    print(f"   训练批次数: {len(train_loader)}")
    print(f"   验证批次数: {len(valid_loader)}")

    # 9. 创建模型
    print("\n4️⃣ 创建模型...")
    num_classes = config['model']['num_classes']

    try:
        model = create_model(num_classes=num_classes, pretrained=config['model']['pretrained'])
        model.to(device)

        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"   ✓ 模型创建成功")
        print(f"     模型类型: Faster R-CNN with ResNet50-FPN")
        print(f"     类别数: {num_classes} (0=background, 1=pig, 2=person)")
        print(f"     总参数量: {total_params:,}")
        print(f"     可训练参数: {trainable_params:,}")
    except Exception as e:
        print(f"   ✗ 模型创建失败: {e}")
        return

    # 10. 设置优化器
    print("\n5️⃣ 设置优化器...")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(
        params,
        lr=config['training']['learning_rate'],
        momentum=config['training']['momentum'],
        weight_decay=config['training']['weight_decay']
    )

    scheduler = StepLR(
        optimizer,
        step_size=config['training']['step_size'],
        gamma=config['training']['gamma']
    )

    print(f"   优化器: SGD")
    print(f"   学习率: {config['training']['learning_rate']}")
    print(f"   训练轮数: {config['training']['num_epochs']}")

    # 11. 创建模型保存目录
    os.makedirs('models', exist_ok=True)

    # 12. 开始训练
    print("\n" + "=" * 60)
    print("🔥 开始训练")
    print("=" * 60)

    best_loss = float('inf')
    num_epochs = config['training']['num_epochs']

    for epoch in range(num_epochs):
        print(f"\n📊 Epoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        # 训练一个epoch
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch + 1)

        # 计算验证损失
        val_loss = validate_loss(model, valid_loader, device)

        # 显示结果
        print(f"\n   训练损失: {train_loss:.4f}")
        print(f"   验证损失: {val_loss:.4f}")

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            save_model(model, 'models/best_model.pth')
            print(f"   💾 新的最佳模型已保存! (损失: {val_loss:.4f})")

        # 每3个epoch保存一次检查点
        if (epoch + 1) % 3 == 0:
            checkpoint_path = f'models/checkpoint_epoch_{epoch + 1}.pth'
            save_model(model, checkpoint_path)
            print(f"   📁 检查点保存: {checkpoint_path}")

        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"   📈 当前学习率: {current_lr:.6f}")

        # 进度摘要
        print(f"\n   🔄 进度: {epoch + 1}/{num_epochs} epochs")
        print(f"   🎯 最佳损失: {best_loss:.4f}")
        print("-" * 40)

    # 13. 训练完成
    print("\n" + "=" * 60)
    print("🎉 训练完成!")
    print("=" * 60)

    # 保存最终模型
    save_model(model, 'models/final_model.pth')

    # 输出总结
    print(f"\n📁 模型保存位置:")
    print(f"   最佳模型: models/best_model.pth (损失: {best_loss:.4f})")
    print(f"   最终模型: models/final_model.pth")

    print(f"\n📊 训练统计:")
    print(f"   总训练轮数: {num_epochs}")
    print(f"   训练图片数: {len(train_dataset)}")
    print(f"   验证图片数: {len(valid_dataset)}")
    print(f"   最终训练损失: {train_loss:.4f}")
    print(f"   最终验证损失: {val_loss:.4f}")

    print(f"\n🎯 下一步:")
    print(f"   1. 测试模型: python test_model.py")
    print(f"   2. 启动Web应用: python app.py")
    print(f"   3. 浏览器访问: http://localhost:5000")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
    main()