import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load models
data = pickle.load(open("models.pkl", "rb"))
accuracy = data["accuracy"]

model_dict = {
    "logistic": data["logistic"],
    "svm": data["svm"],
    "knn": data["knn"]
}

# Auto-select best model
best_model_name = max(accuracy, key=accuracy.get)
model = model_dict[best_model_name]

# Page config
st.set_page_config(page_title="Stress Predictor", page_icon="🧠", layout="wide")

# 🎨 CLEAN DARK THEME
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #0B0F19;
    color: #EAEAEA;
}

/* Title */
h1 {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

/* Result card */
.result-card {
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-top: 25px;
}

/* Colors */
.low {
    background: #1B5E20;
}
.medium {
    background: #E65100;
}
.high {
    background: #B71C1C;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #00C9FF, #92FE9D);
    color: black;
    font-size: 16px;
    border-radius: 12px;
    padding: 10px 25px;
    border: none;
}
.stButton>button:hover {
    opacity: 0.9;
}

/* Card effect */
[data-testid="stVerticalBlock"] {
    background: rgba(255,255,255,0.03);
    padding: 20px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("🧠 Student Stress Level Predictor")
st.markdown("#### 💡 Analyze your stress using AI")

# Show best model
st.caption(f"🤖 Best Model Selected Automatically: {best_model_name.upper()}")

# Layout
col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("📚 Study Hours", 0, 12, 4)
    sleep_hours = st.slider("😴 Sleep Hours", 0, 12, 6)
    social_activity = st.slider("👥 Social Activity", 0, 5, 2)

with col2:
    screen_time = st.slider("📱 Screen Time", 0, 12, 5)
    exam_pressure = st.slider("📊 Exam Pressure", 1, 10, 5)

# Predict
if st.button("🚀 Predict Stress Level"):
    input_data = np.array([[study_hours, sleep_hours, social_activity, screen_time, exam_pressure]])

    prediction = model.predict(input_data)[0]

    # 🎯 RESULT DISPLAY (FIXED + IMPROVED)
    if prediction == "Low":
        st.markdown("""
        <div class="result-card low">
            <h2>Stress Level: LOW</h2>
            <h1>😊 LOW STRESS</h1>
            <p>You are doing great! Keep maintaining balance.</p>
        </div>
        """, unsafe_allow_html=True)

    elif prediction == "Medium":
        st.markdown("""
        <div class="result-card medium">
            <h2>Stress Level: MEDIUM</h2>
            <h1>⚠️ MODERATE STRESS</h1>
            <p>Take breaks, relax and manage your time better.</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="result-card high">
            <h2>Stress Level: HIGH</h2>
            <h1>🚨 HIGH STRESS</h1>
            <p>Take care! Reduce workload and focus on your health.</p>
        </div>
        """, unsafe_allow_html=True)

    # 📊 Chart
    st.subheader("📊 Your Lifestyle Overview")

    labels = ["Study", "Sleep", "Social", "Screen", "Pressure"]
    values = [study_hours, sleep_hours, social_activity, screen_time, exam_pressure]

    c1, c2, c3 = st.columns([1,2,1])

    with c2:
        fig, ax = plt.subplots(figsize=(5,3))

        fig.patch.set_facecolor("#0B0F19")
        ax.set_facecolor("#0B0F19")

        ax.bar(labels, values)

        ax.tick_params(colors='white')
        ax.set_title("Your Lifestyle Pattern", color='white')

        for spine in ax.spines.values():
            spine.set_color('white')

        st.pyplot(fig)

# Footer
st.markdown("---")
st.caption("✨ ML Project | Streamlit + Scikit-learn")