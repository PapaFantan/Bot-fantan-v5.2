import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Đọc dữ liệu từ file CSV
DATA_PATH = "fantan_data.csv"
MODEL_PATH = "fantan_model_v5.pkl"

try:
    df = pd.read_csv(DATA_PATH)

    # Giả sử dữ liệu có dạng: cột 1–5 là kết quả trước đó, cột 6 là kết quả kế tiếp
    X = df.iloc[:, :-1]  # 5 cột đầu
    y = df.iloc[:, -1]   # cột cuối

    # Huấn luyện mô hình
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Lưu model ra file .pkl
    joblib.dump(model, MODEL_PATH)
    print("✅ Huấn luyện thành công. Model đã lưu vào fantan_model_v5.pkl")

except Exception as e:
    print(f"❌ Lỗi khi huấn luyện model: {e}")