from ultralytics import YOLO
import cv2
import os

def main():
    # MODELİN YÜKLENMESİ
    model_path = 'best.pt'
    
    if not os.path.exists(model_path):
        print(f"HATA: '{model_path}' dosyası bulunamadı!")
        print("Lütfen best.pt dosyasının bu kod ile aynı klasörde olduğundan emin olun.")
        return

    print(f"Model yükleniyor: {model_path}")
    model = YOLO(model_path)

    # TEST EDİLECEK RESİM
    
    print("\n--- TEST AŞAMASI ---")
    image_path = input("Lütfen test etmek istediğiniz resmin adını veya yolunu yazın (Test için 'dataset/test/images/' klasöründeki resimleri kullanabilirsiniz.): ")
    
    image_path = image_path.strip('"').strip("'")

    if not os.path.exists(image_path):
        print(f"HATA: Belirttiğiniz resim bulunamadı: {image_path}")
        return

    # TAHMİN
    print(f"Şu resim analiz ediliyor: {image_path}")
    results = model(image_path)

    # SONUCU GÖSTER VE KAYDET
    for result in results:
        # Sonucu çiz
        sonuc_resmi = result.plot()

        # Kaydet
        output_name = "test_sonucu.jpg"
        cv2.imwrite(output_name, sonuc_resmi)
        print(f"Başarılı! Sonuç '{output_name}' olarak kaydedildi.")
        
        # Ekranda Göster
        cv2.imshow("Yapay Zeka Tahmini (Cikis icin bir tusa basin)", sonuc_resmi)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()