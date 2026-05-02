# 🏠 House Price Prediction using Machine Learning

## 📌 Overview

This project predicts house prices based on features like area, bedrooms, and bathrooms using machine learning regression models. It also includes an interactive dashboard built with Streamlit.

---

## 🎯 Objective

* Predict house prices accurately
* Understand feature relationships
* Build an end-to-end ML pipeline
* Create a real-time prediction dashboard

---

## 🧠 Tech Stack

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Streamlit
* Joblib

---

## 📂 Project Structure

```
House-Price-Prediction/
│
├── data/
│   ├── raw/
│   │   └── housing.csv
│   │
│   └── processed/
│       └── housing_clean.csv
│
├── images/
│   ├── actual_vs_predicted.png
│   ├── areavsprice.png
│   ├── dashboard.png
│   ├── feature_correlation.png
│   ├── prediction.png
│   ├── prediction1.png
│   └── price_distribution.png
│
├── models/
│   └── house_price_model.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── outputs/
│   └── metrics.txt
│
├── src/
│   ├── data_preprocessing.py
│   ├── evaluate_model.py
│   ├── feature_engineering.py
│   ├── predict.py
│   └── train_model.py
│
├── app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Exploratory Data Analysis

### 📈 Price Distribution

![Price Distribution](images/price_distribution.png)

### 🔥 Feature Correlation Heatmap

![Correlation](images/feature_correlation.png)

### 📉 Area vs Price

![Area vs Price](images/areavsprice.png)

---

## 🤖 Model Training

Models used:

* Linear Regression
* Random Forest Regressor 🌳

---

## 📊 Model Performance

### 📈 Actual vs Predicted Prices

![Prediction](images/actual_vs_predicted.png)

👉 The model shows strong alignment with actual values, indicating good performance.

---

## 🌐 Dashboard

### 🖥️ Dashboard Preview

![Dashboard](images/dashboard.png)

👉 Users can input property details and instantly get predicted prices.

---

## 📊 Additional Outputs

### 📸 Sample Prediction Output

![Prediction Output](images/prediction.png)

### 📸 Additional Result

![Prediction Output 2](images/prediction1.png)

---

## 🚀 How to Run

### 1. Clone repository

git clone https://github.com/VaishnavaDevi-R/House-Price-Prediction-ML.git

### 2. Install dependencies

pip install -r requirements.txt

### 3. Run ML pipeline

python main.py

### 4. Run dashboard

streamlit run app.py

---

## 🏠 Sample Input

* Area: 1500 sq ft
* Bedrooms: 3
* Bathrooms: 2

## 💰 Output

Predicted Price: ₹75,00,000 (approx)

---

## 📚 Learning Outcomes

* End-to-end ML workflow
* Data preprocessing & feature engineering
* Model evaluation techniques
* Visualization & insights
* Dashboard development

---

## 💼 Use Cases

* Real estate price estimation
* Property investment analysis
* Loan valuation support

---

## 👨‍💻 Author

**Vaishnava Devi**

---

## ⭐ Support

If you like this project, consider giving it a ⭐ on GitHub!
