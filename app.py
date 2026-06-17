import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #dbeafe 0%,
        #e0e7ff 50%,
        #f3e8ff 100%
    );
}

.block-container {
    padding-top: 1rem;
    max-width: 1400px;
}

.main-title {
    text-align: center;
    font-size: 70px;
    font-weight: 800;
    color: #071330;
}

.sub-title {
    text-align: center;
    font-size: 24px;
    color: #4b5563;
    margin-bottom: 40px;
}

.card {
    background: white;
    padding: 25px;
    border-radius: 20px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}

.blue-heading {
    color: #2563eb;
    font-size: 34px;
    font-weight: 700;
}

.result-box {
    background: #ecfdf5;
    border: 1px solid #bbf7d0;
    border-radius: 15px;
    padding: 25px;
}

.summary-box {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 15px;
    padding: 15px;
}

.stButton > button {
    width: 100%;
    height: 60px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(
        90deg,
        #2563eb,
        #1d4ed8
    );
    color: white;
    font-size: 22px;
    font-weight: 600;
}

.stButton > button:hover {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.markdown("""
<div class="main-title">
Customer Churn Prediction
</div>

<div class="sub-title">
Enter customer details below to predict whether the customer will leave or stay.
</div>
""", unsafe_allow_html=True)

# =========================
# LAYOUT
# =========================
col1, col2 = st.columns(2)

# =========================
# LEFT CARD
# =========================
with col1:

    st.markdown(
        '<div class="blue-heading">👤 Customer Details</div>',
        unsafe_allow_html=True
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=100,
        value=850
    )

    tenure = st.number_input(
        "Tenure (in months)",
        min_value=1,
        value=10
    )

    predict = st.button("📊 Predict")

# =========================
# RIGHT CARD
# =========================
with col2:

    st.markdown(
        '<div class="blue-heading">📊 Prediction Result</div>',
        unsafe_allow_html=True
    )

    if predict:

        gender_value = 1 if gender == "Male" else 0

        input_data = np.array([
            [
                gender_value,
                age,
                monthly_charges,
                tenure
            ]
        ])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]

        probabilities = model.predict_proba(input_scaled)[0]

        stay_prob = probabilities[0] * 100
        churn_prob = probabilities[1] * 100

        # RESULT BOX
        if prediction == 0:

            st.markdown(f"""
            <div class="result-box">
            <h1 style="color:#16a34a;">
            ✅ Customer Will Stay
            </h1>

            <p style="font-size:22px;">
            This customer is not likely to churn.
            </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div style="
            background:#fef2f2;
            border:1px solid #fecaca;
            border-radius:15px;
            padding:25px;">
            <h1 style="color:#dc2626;">
            ❌ Customer Will Leave
            </h1>

            <p style="font-size:22px;">
            This customer is likely to churn.
            </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # =====================
        # PROBABILITIES
        # =====================
        st.markdown("## Prediction Probabilities")

        st.write(
            f"🟢 Not Churn (Stay): {stay_prob:.2f}%"
        )

        st.progress(int(stay_prob))

        st.write(
            f"🔴 Churn (Leave): {churn_prob:.2f}%"
        )

        st.progress(int(churn_prob))

        st.markdown("---")

        # =====================
        # SUMMARY
        # =====================
        st.markdown("""
        <div class="summary-box">
        <h3 style="color:#2563eb;">
        ℹ️ Customer Summary
        </h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        **Gender:** {gender}

        **Age:** {age}

        **Monthly Charges:** {monthly_charges}

        **Tenure:** {tenure} months
        """)

    else:

        st.info(
            "Enter customer details and click Predict."
        )
        # =====================================
# MODEL COMPARISON SECTION
# =====================================

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("---")

st.markdown("""
<h2 style='color:#2563eb; text-align:center;'>
🤖 Model Comparison
</h2>
""", unsafe_allow_html=True)

comparison_df = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "KNN"
    ],
    "Accuracy (%)": [
        82,
        85,
        90,
        80
    ]
})

st.dataframe(
    comparison_df,
    use_container_width=True
)

st.markdown("### 📊 Accuracy Comparison")

chart_df = comparison_df.set_index("Model")

st.bar_chart(chart_df)

st.success(
    "🏆 Best Model Selected: Random Forest (90% Accuracy)"
)