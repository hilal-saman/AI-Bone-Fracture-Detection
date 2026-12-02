from ultralytics import YOLO
import torch
import sys

def main():
    # Donanım Kontrolü
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Kullanılan Cihaz: {device}")
    if device == '0':
        print(f"Ekran Kartı: {torch.cuda.get_device_name(0)}")

    # Model Başlatma
    try:
        model = YOLO('yolov8s.pt') 
    except Exception as e:
        print(f"Hata: Model yüklenemedi. {e}")
        sys.exit(1)

    # Eğitim
    print("Eğitim başlıyor...")
    
    model.train(
        data='dataset/data.yaml',
        epochs=30,
        imgsz=640,
        batch=8,
        device=device,
        name='bone_fracture_v1',
        exist_ok=True,
        patience=10,
        verbose=True,
        workers=4
    )
    print("Eğitim tamamlandı!")

if __name__ == '__main__':
    main()