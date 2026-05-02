import streamlit as st
import joblib
import numpy as np
from PIL import Image

# -------------------------------
# 🎨 PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# -------------------------------
# 💅 ULTRA UI CSS
# -------------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e293b, #020617);
    color: white;
}

/* Title */
.title {
    font-size: 50px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #38bdf8, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cbd5f5;
    margin-bottom: 30px;
}

/* Glass Card */
.card {
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 25px;
    backdrop-filter: blur(15px);
    border: 1px solid rgba(255,255,255,0.1);
    text-align: center;
    box-shadow: 0 0 25px rgba(56,189,248,0.2);
}

/* Price Glow */
.price {
    font-size: 42px;
    font-weight: bold;
    color: #38bdf8;
}

/* Button */
div.stButton > button {
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    color: white;
    border-radius: 12px;
    height: 50px;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
    border: none;
    box-shadow: 0 0 10px rgba(99,102,241,0.7);
}

div.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(56,189,248,0.9);
}

/* Metrics */
.metric-card {
    background: rgba(255,255,255,0.05);
    padding: 15px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.1);
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 📦 LOAD MODEL
# -------------------------------
model = joblib.load("models/house_price_model.pkl")

# -------------------------------
# 📌 SIDEBAR
# -------------------------------
st.sidebar.title("🏠 Navigation")
menu = st.sidebar.radio("Go to", ["🏡 Predict Price", "📊 Model Insights"])

# -------------------------------
# 🏠 MAIN PAGE
# -------------------------------
if menu == "🏡 Predict Price":

    st.markdown('<div class="title">AI House Price Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Smart pricing powered by Machine Learning</div>', unsafe_allow_html=True)

    st.write("")

    # Inputs
    col1, col2, col3 = st.columns(3)

    with col1:
        area = st.number_input("📐 Area (sq ft)", 300, 5000, 1500)

    with col2:
        bedrooms = st.number_input("🛏 Bedrooms", 1, 10, 3)

    with col3:
        bathrooms = st.number_input("🛁 Bathrooms", 1, 5, 2)

    st.write("")

    # Prediction
    if st.button("🚀 Predict Price"):
        input_data = np.array([[area, bedrooms, bathrooms]])
        prediction = model.predict(input_data)[0]

        st.markdown(f"""
        <div class="card">
            <h2>💰 Estimated Price</h2>
            <div class="price">₹ {int(prediction):,}</div>
        </div>
        """, unsafe_allow_html=True)

    # Quick Stats
    st.write("")
    st.markdown("### ⚡ Quick Highlights")

    c1, c2, c3 = st.columns(3)

    c1.markdown('<div class="metric-card">🌳 Random Forest Model</div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric-card">📈 Regression Task</div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric-card">🎯 High Accuracy</div>', unsafe_allow_html=True)

# -------------------------------
# 📊 INSIGHTS PAGE
# -------------------------------
elif menu == "📊 Model Insights":

    st.markdown('<div class="title">Model Insights</div>', unsafe_allow_html=True)

    st.write("")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Model", "Random Forest 🌳")
        st.metric("Type", "Regression 📈")

    with col2:
        st.metric("Features", "3 Inputs")
        st.metric("Performance", "R² ≈ 0.95+")

    st.write("")
    st.markdown("### 📈 Prediction Performance")

    try:
        image = Image.open("images/actual_vs_predicted.png")
        st.image(image, caption="Actual vs Predicted Prices")
    except:
        st.warning("Run main.py first to generate graph.")