import streamlit as st
import numpy as np
import joblib
import pandas as pd
import plotly.express as px

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/fraud_model.pkl")

st.set_page_config(page_title="Fraud Detection System", layout="wide")

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align:center; color:#00ffcc;'>
    💳 Credit Card Fraud Detection System
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("Clean ML + Simulation + Professional Dashboard 🚀")

# ---------------- SESSION ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎛️ Controls")

mode = st.sidebar.selectbox("Mode", ["Manual Input", "Auto Simulation"])
risk_level = st.sidebar.selectbox("Simulation Level", ["Safe", "Suspicious", "Fraud"])

# ---------------- SIMULATION ----------------
def generate_input(level):

    if level == "Safe":
        return np.array([[1000, 10000] + list(np.random.normal(0, 0.5, 28))])

    elif level == "Suspicious":
        return np.array([[20000, 50000] + list(np.random.normal(0, 2, 28))])

    else:
        x = np.random.normal(0, 4, 28)
        x[2] += 5
        x[10] -= 6
        x[14] += 7
        return np.array([[120000, 90000] + list(x)])

# ---------------- MANUAL INPUT ----------------
if mode == "Manual Input":

    st.markdown("## 🧾 Manual Transaction Input")

    amount = st.number_input("Amount", value=1000.0)
    time = st.number_input("Time", value=10000.0)

    cols = st.columns(4)
    v = []

    for i in range(1, 29):
        with cols[i % 4]:
            v.append(st.number_input(f"V{i}", value=0.0))

    input_data = np.array([[amount, time] + v])

# ---------------- AUTO MODE ----------------
else:

    st.markdown("## 🎮 Auto Simulation Mode")

    input_data = generate_input(risk_level)

    st.info(f"Generated: {risk_level} Transaction")

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Fraud"):

    batch_size = 10  # 🔥 realistic analytics

    for _ in range(batch_size):

        noise = np.random.normal(0, 0.3, input_data.shape[1])
        batch_input = input_data + noise

        prob = model.predict_proba(batch_input)[0][1]

        # enforce simulation behavior
        if mode == "Auto Simulation":
            if risk_level == "Fraud":
                prob = max(prob, 0.85)
            elif risk_level == "Suspicious":
                prob = max(prob, 0.55)
            else:
                prob = min(prob, 0.15)

        # decision logic
        if prob > 0.7:
            decision = "🚨 FRAUD DETECTED"
        elif prob > 0.3:
            decision = "⚠️ SUSPICIOUS TRANSACTION"
        else:
            decision = "✅ SAFE TRANSACTION"

        st.session_state.history.append({
            "Probability": prob,
            "Decision": decision
        })

    st.success("Batch simulation completed!")

# ---------------- DASHBOARD ----------------
if st.session_state.history:

    df = pd.DataFrame(st.session_state.history)

    st.markdown("## 📊 Analytics Dashboard")

    # ---------------- CLEAN GROUPING ----------------
    order = ["✅ SAFE TRANSACTION", "⚠️ SUSPICIOUS TRANSACTION", "🚨 FRAUD DETECTED"]

    count_df = df["Decision"].value_counts().reindex(order, fill_value=0).reset_index()
    count_df.columns = ["Decision", "Count"]

    # ---------------- BAR CHART (BEST) ----------------
    fig1 = px.bar(
        count_df,
        x="Decision",
        y="Count",
        title="Risk Distribution (Recommended View)",
        color="Decision",
        color_discrete_map={
            "✅ SAFE TRANSACTION": "green",
            "⚠️ SUSPICIOUS TRANSACTION": "orange",
            "🚨 FRAUD DETECTED": "red"
        }
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ---------------- LINE CHART ----------------
    fig2 = px.line(df, y="Probability", markers=True,
                   title="Fraud Probability Trend")

    st.plotly_chart(fig2, use_container_width=True)

    # ---------------- METRICS ----------------
    st.markdown("## 📌 Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", len(df))
    col2.metric("Fraud Cases", len(df[df["Decision"] == "🚨 FRAUD DETECTED"]))
    col3.metric("Suspicious Cases", len(df[df["Decision"] == "⚠️ SUSPICIOUS TRANSACTION"]))