import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from src.data_preprocessing import load_data, clean_data, save_processed_data
from src.feature_engineering import create_features
from src.train_model import train_models
from src.evaluate_model import evaluate_model
from src.predict import predict_price
from sklearn.metrics import r2_score

print("🚀 Starting House Price Prediction Project...")

# -------------------------------
# 📁 Create Required Folders
# -------------------------------
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)

data_path = "data/raw/housing.csv"

# -------------------------------
# 🔧 Generate REALISTIC Dataset
# -------------------------------
if not os.path.exists(data_path) or os.stat(data_path).st_size == 0:
    print("⚠️ Creating realistic dataset...")

    area = np.random.randint(500, 3000, 300)
    bedrooms = np.random.randint(1, 5, 300)
    bathrooms = np.random.randint(1, 4, 300)

    # Realistic pricing formula
    price = (
        area * 3000 +
        bedrooms * 500000 +
        bathrooms * 300000 +
        np.random.randint(-200000, 200000, 300)
    )

    df = pd.DataFrame({
        'area': area,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'price': price
    })

    df.to_csv(data_path, index=False)
    print("✅ Dataset created!")

# -------------------------------
# 📥 Load & Clean Data
# -------------------------------
df = load_data(data_path)
df = clean_data(df)

# -------------------------------
# ⚙️ Feature Engineering
# -------------------------------
df = create_features(df)

# Save processed data
save_processed_data(df, "data/processed/housing_clean.csv")

print("✅ Data ready:", df.shape)

# -------------------------------
# 🎯 Split Data
# -------------------------------
X = df[['area', 'bedrooms', 'bathrooms']]
y = df['price']

# -------------------------------
# 🤖 Train Models
# -------------------------------
lr, rf, X_test, y_test = train_models(X, y)

print("✅ Models trained")

# -------------------------------
# 🔮 Predictions
# -------------------------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# -------------------------------
# 📊 Evaluation
# -------------------------------
lr_metrics = evaluate_model(y_test, lr_pred)
rf_metrics = evaluate_model(y_test, rf_pred)

print("\n📊 Linear Regression")
print("MAE:", lr_metrics[0])
print("RMSE:", lr_metrics[1])
print("R²:", lr_metrics[2])

print("\n🌳 Random Forest")
print("MAE:", rf_metrics[0])
print("RMSE:", rf_metrics[1])
print("R²:", rf_metrics[2])

# Save metrics
with open("outputs/metrics.txt", "w") as f:
    f.write("Linear Regression:\n")
    f.write(str(lr_metrics) + "\n\n")
    f.write("Random Forest:\n")
    f.write(str(rf_metrics))

print("✅ Metrics saved")

# -------------------------------
# 📈 Visualization (FINAL GRAPH)
# -------------------------------
plt.figure()

plt.scatter(y_test, rf_pred)

# Perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle='--'
)

# R² Score
r2 = r2_score(y_test, rf_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title(f"Actual vs Predicted (R² = {r2:.2f})")

plt.savefig("images/actual_vs_predicted.png")
plt.show()

print("✅ Graph saved")

# -------------------------------
# 💾 Save Model
# -------------------------------
joblib.dump(rf, "models/house_price_model.pkl")
print("✅ Model saved")

# -------------------------------
# 🏠 Sample Prediction
# -------------------------------
sample = [1500, 3, 2]
pred = predict_price(rf, sample)

print("\n🏠 Sample Prediction")
print("Input:", sample)
print("Predicted Price: ₹", int(pred))

print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")