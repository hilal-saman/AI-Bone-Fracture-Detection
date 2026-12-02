from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import os
import time
from werkzeug.utils import secure_filename

app = Flask(__name__)

# AYARLAR 
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

# MODELİ YÜKLE 
print("Yapay Zeka Modeli Yükleniyor Lütfen bekleyin.")
try:
    model = YOLO('../best.pt')
    print("Model başarıyla yüklendi!")
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Dosya bulunamadı'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Dosya seçilmedi'}), 400

    if file:
        # Dosyayı Kaydet
        filename = secure_filename(file.filename)
        unique_filename = f"{int(time.time())}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        # Model Çalıştır
        results = model(filepath)
        result = results[0]

        # Sonucu Çiz ve Kaydet
        plotted_image = result.plot()
        result_filename = f"res_{unique_filename}"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        cv2.imwrite(result_path, plotted_image)

        # Tüm Kırıkları Listele
        detections = []
        
        if len(result.boxes) > 0:
            for box in result.boxes:

                raw_conf = float(box.conf[0])
                
                score = round(raw_conf * 100)
                
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                # Listeye ekle
                detections.append({
                    'class_name': class_name,
                    'score': score,
                    'score_text': f"%{score}"
                })
                
            # Listeyi güven skoruna göre sırala
            detections = sorted(detections, key=lambda x: x['score'], reverse=True)
        
        # 5. Sonuçları Gönder
        return jsonify({
            'result_image': result_path.replace('\\', '/'),
            'detections': detections
        })

if __name__ == '__main__':
    app.run(debug=False)