from flask import Flask, render_template, request, jsonify, send_file
import os
from werkzeug.utils import secure_filename
from predict import PigPersonAnnotator
import json
from datetime import datetime
import cv2

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file

# 确保文件夹存在
for folder in [app.config['UPLOAD_FOLDER'], app.config['RESULT_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# 加载模型
model_path = 'models/best_model.pth'
annotator = PigPersonAnnotator(model_path)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        # 保存上传的文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"

        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(upload_path)

        # 生成结果文件名
        result_filename = f"annotated_{unique_filename}"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)

        try:
            # 进行预测和标注
            annotated_image, coco_result = annotator.visualize(upload_path, result_path)

            # 保存COCO标注结果
            annotation_filename = f"annotations_{unique_filename.rsplit('.', 1)[0]}.json"
            annotation_path = os.path.join(app.config['RESULT_FOLDER'], annotation_filename)

            with open(annotation_path, 'w') as f:
                json.dump(coco_result, f, indent=2)

            # 统计信息
            stats = {
                'total_objects': len(coco_result['annotations']),
                'pigs': len([a for a in coco_result['annotations'] if a['category_id'] == 1]),
                'persons': len([a for a in coco_result['annotations'] if a['category_id'] == 2]),
                'image_size': f"{coco_result['image_info']['width']}x{coco_result['image_info']['height']}"
            }

            return jsonify({
                'success': True,
                'original_image': f'/static/uploads/{unique_filename}',
                'annotated_image': f'/static/results/{result_filename}',
                'annotations': coco_result['annotations'],
                'stats': stats,
                'annotation_file': f'/static/results/{annotation_filename}'
            })

        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'File type not allowed'}), 400


@app.route('/batch_upload', methods=['POST'])
def batch_upload():
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files part'}), 400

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

                results.append({
                    'filename': filename,
                    'original': f'/static/uploads/{unique_filename}',
                    'annotated': f'/static/results/{result_filename}',
                    'objects': len(coco_result['annotations'])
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

    return jsonify({'error': 'File not found'}), 404


if __name__ == '__main__':
    # 如果模型不存在，先训练模型
    if not os.path.exists(model_path):
        print("Model not found. Please run train.py first.")
        # 或者在这里调用训练函数
        # from train import main
        # main()

    app.run(debug=True, port=5000)