import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as patches


def draw_predictions(image, boxes, labels, scores, classes, threshold=0.5):
    """
    在图片上绘制预测框
    """
    image = image.copy()
    h, w = image.shape[:2]

    # 颜色映射
    colors = {
        1: (255, 0, 0),  # 红色 - pig
        2: (0, 255, 0)  # 绿色 - person
    }

    for box, label, score in zip(boxes, labels, scores):
        if score < threshold:
            continue

        x1, y1, x2, y2 = box.astype(int)

        # 确保坐标在图片范围内
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        # 选择颜色
        color = colors.get(int(label), (0, 0, 255))

        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # 绘制标签文本
        label_text = f"{classes[int(label)]}: {score:.2f}"

        # 计算文本背景大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )

        # 绘制文本背景
        cv2.rectangle(
            image,
            (x1, y1 - text_height - 10),
            (x1 + text_width, y1),
            color,
            -1
        )

        # 绘制文本
        cv2.putText(
            image,
            label_text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    return image


def plot_predictions(image, boxes, labels, scores, classes, threshold=0.5):
    """
    使用matplotlib绘制预测结果
    """
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)

    colors = ['red', 'green']  # pig: red, person: green

    for box, label, score in zip(boxes, labels, scores):
        if score < threshold:
            continue

        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1

        # 绘制边界框
        rect = Rectangle(
            (x1, y1), width, height,
            linewidth=2,
            edgecolor=colors[int(label) - 1],
            facecolor='none'
        )
        ax.add_patch(rect)

        # 添加标签文本
        label_text = f"{classes[int(label)]}: {score:.2f}"
        ax.text(
            x1, y1 - 10,
            label_text,
            color='white',
            bbox=dict(facecolor=colors[int(label) - 1], alpha=0.8, edgecolor='none'),
            fontsize=10
        )

    ax.axis('off')
    plt.tight_layout()
    return fig