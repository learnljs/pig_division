from flask import Flask, render_template, request, jsonify, send_file
import os
from werkzeug.utils import secure_filename
from predict import PigPersonAnnotator
import json
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大 16MB 文件

# 确保文件夹存在
for folder in [app.config['UPLOAD_FOLDER'], app.config['RESULT_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# 加载模型
model_path = os.getenv('MODEL_PATH', './runs/segment/pig-person-seg/weights/best.pt')
conf_threshold = float(os.getenv('CONF_THRESHOLD', '0.25'))
iou_threshold = float(os.getenv('IOU_THRESHOLD', '0.7'))
model_device = os.getenv('MODEL_DEVICE') or None

annotator = PigPersonAnnotator(
    model_path,
    conf=conf_threshold,
    iou=iou_threshold,
    device=model_device
)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _count_by_name(annotations, name):
    name = name.lower()
    return len([a for a in annotations if a.get('category_name', '').lower() == name])


def _class_counts(annotations):
    counts = {}
    for ann in annotations:
        cname = ann.get('category_name', 'unknown')
        counts[cname] = counts.get(cname, 0) + 1
    return counts


def _mask_stats(annotations):
    mask_count = 0
    total_area = 0.0
    for ann in annotations:
        segmentation = ann.get('segmentation', [])
        if segmentation:
            mask_count += 1
        total_area += float(ann.get('area', 0.0))
    avg_area = total_area / len(annotations) if annotations else 0.0
    return mask_count, total_area, avg_area


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': '未找到上传文件'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': '未选择文件'}), 400

    if file and allowed_file(file.filename):
        # 保存上传文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"

        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(upload_path)

        # 生成结果文件名
        result_filename = f"annotated_{unique_filename}"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

        try:
            # 推理并可视化
            annotated_image, coco_result = annotator.visualize(upload_path, result_path)

            # 保存 COCO 风格结果
            annotation_filename = f"annotations_{unique_filename.rsplit('.', 1)[0]}.json"
            annotation_path = os.path.join(app.config['RESULT_FOLDER'], annotation_filename)

            with open(annotation_path, 'w') as f:
                json.dump(coco_result, f, indent=2)

            annotations = coco_result.get('annotations', [])
            mask_count, total_area, avg_area = _mask_stats(annotations)

            stats = {
                'total_objects': len(annotations),
                'mask_objects': mask_count,
                'total_area': round(total_area, 2),
                'avg_area': round(avg_area, 2),
                'pigs': _count_by_name(annotations, 'pig'),
                'persons': _count_by_name(annotations, 'person'),
                'class_counts': _class_counts(annotations),
                'image_size': f"{coco_result['image_info']['width']}x{coco_result['image_info']['height']}"
            }

            return jsonify({
                'success': True,
                'original_image': f'/static/uploads/{unique_filename}',
                'annotated_image': f'/static/results/{result_filename}',
                'annotations': annotations,
                'stats': stats,
                'annotation_file': f'/static/results/{annotation_filename}'
            })

        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': '文件类型不支持'}), 400


@app.route('/batch_upload', methods=['POST'])
def batch_upload():
    if 'files[]' not in request.files:
        return jsonify({'error': '未找到文件列表'}), 400

    files = request.files.getlist('files[]')
    results = []

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            unique_filename = f"{timestamp}_{filename}"

            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(upload_path)

            result_filename = f"annotated_{unique_filename}"
            result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

            try:
                annotated_image, coco_result = annotator.visualize(upload_path, result_path)

                annotation_filename = f"annotations_{unique_filename.rsplit('.', 1)[0]}.json"
                annotation_path = os.path.join(app.config['RESULT_FOLDER'], annotation_filename)

                with open(annotation_path, 'w') as f:
                    json.dump(coco_result, f, indent=2)

                annotations = coco_result.get('annotations', [])
                mask_count, total_area, avg_area = _mask_stats(annotations)

                results.append({
                    'filename': filename,
                    'original': f'/static/uploads/{unique_filename}',
                    'annotated': f'/static/results/{result_filename}',
                    'annotation_file': f'/static/results/{annotation_filename}',
                    'objects': len(annotations),
                    'stats': {
                        'mask_objects': mask_count,
                        'total_area': round(total_area, 2),
                        'avg_area': round(avg_area, 2),
                        'class_counts': _class_counts(annotations)
                    }
                })

            except Exception as e:
                results.append({
                    'filename': filename,
                    'error': str(e)
                })

    return jsonify({
        'success': True,
        'results': results,
        'total_files': len(files),
        'processed_files': len([r for r in results if 'error' not in r])
    })


@app.route('/download_annotations/<filename>')
def download_annotations(filename):
    annotation_path = os.path.join(app.config['RESULT_FOLDER'], filename)

    if os.path.exists(annotation_path):
        return send_file(annotation_path, as_attachment=True)

    return jsonify({'error': '文件不存在'}), 404


if __name__ == '__main__':
    if not os.path.exists(model_path):
        print(f"未找到模型：{model_path}")
        print("请先训练模型或设置 MODEL_PATH 指向已有的 YOLOv11 分割权重。")

    app.run(debug=True, port=5000)
