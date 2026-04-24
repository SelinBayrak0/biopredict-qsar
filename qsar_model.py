import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def main():
    print("QSAR Model Pipeline Başlatılıyor...\n")

    # 1. Dummy Veri Üretimi
    # 100 örnek (samples), 50 özellik (features)
    X = np.random.rand(100, 50) 
    
    # 100 örnek için sürekli hedef değişkeni (pIC50 - tahmini 0-10 arası değerler)
    y = np.random.rand(100) * 10 
    
    print(f"Veri Seti Oluşturuldu: X boyutu {X.shape}, y boyutu {y.shape}")

    # 2. Veri Bölme (Data Splitting)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Eğitim seti boyutu: {X_train.shape[0]}")
    print(f"Test seti boyutu: {X_test.shape[0]}\n")

    # 3. Model Kurulumu ve Eğitim
    print("Model eğitiliyor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Tahmin ve Değerlendirme
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)

    print("\n--- Sonuçlar ---")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print("Pipeline başarıyla tamamlandı!")

if __name__ == "__main__":
    main()