import os
import pandas as pd
import numpy as np
import joblib
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 1. CHECK DATASET
# =========================

file_path = "data/creditcard.csv"

print("📂 Checking dataset...")

if not os.path.exists(file_path):
    print("❌ Dataset not found! Put it inside /data folder")
    exit()

if os.path.getsize(file_path) == 0:
    print("❌ Dataset is empty!")
    exit()

# =========================
# 2. LOAD DATA
# =========================

print("📥 Loading dataset...")
df = pd.read_csv(file_path)

print("\n📊 Dataset Info:")
print("Shape:", df.shape)
print("Columns:", df.columns)

if "Class" not in df.columns:
    print("❌ 'Class' column missing!")
    exit()

print("\n✅ Dataset looks good!\n")

# =========================
# 3. REDUCE DATA SIZE (IMPORTANT)
# =========================

df = df.sample(n=50000, random_state=42)
print("⚡ Reduced dataset shape:", df.shape)

# =========================
# 4. PREPROCESSING
# =========================

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 5. HANDLE IMBALANCE (LIGHT SMOTE)
# =========================

sm = SMOTE(sampling_strategy=0.3, random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_train))

# =========================
# 6. TRAIN MODEL (FAST VERSION)
# =========================

model_path = "models/fraud_model.pkl"

if not os.path.exists("models"):
    os.makedirs("models")

print("\n⚙️ Training optimized model...")

model = RandomForestClassifier(
    n_estimators=30,
    max_depth=10,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, model_path)
print("✅ Model saved successfully!")

# =========================
# 7. EVALUATION
# =========================

y_pred = model.predict(X_test)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

if not os.path.exists("images"):
    os.makedirs("images")

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.show()

# =========================
# 8. SIMULATION
# =========================

def generate_transaction():
    return {
        "Time": random.uniform(0, 172792),
        "V1": random.uniform(-5, 5),
        "V2": random.uniform(-5, 5),
        "V3": random.uniform(-5, 5),
        "V4": random.uniform(-5, 5),
        "V5": random.uniform(-5, 5),
        "V6": random.uniform(-5, 5),
        "V7": random.uniform(-5, 5),
        "V8": random.uniform(-5, 5),
        "V9": random.uniform(-5, 5),
        "V10": random.uniform(-5, 5),
        "V11": random.uniform(-5, 5),
        "V12": random.uniform(-5, 5),
        "V13": random.uniform(-5, 5),
        "V14": random.uniform(-5, 5),
        "V15": random.uniform(-5, 5),
        "V16": random.uniform(-5, 5),
        "V17": random.uniform(-5, 5),
        "V18": random.uniform(-5, 5),
        "V19": random.uniform(-5, 5),
        "V20": random.uniform(-5, 5),
        "V21": random.uniform(-5, 5),
        "V22": random.uniform(-5, 5),
        "V23": random.uniform(-5, 5),
        "V24": random.uniform(-5, 5),
        "V25": random.uniform(-5, 5),
        "V26": random.uniform(-5, 5),
        "V27": random.uniform(-5, 5),
        "V28": random.uniform(-5, 5),
        "Amount": random.uniform(1, 50000)
    }

def simulate_transactions(n=10):
    return pd.DataFrame([generate_transaction() for _ in range(n)])

print("\n🔄 Running Live Simulation...\n")

sim_df = simulate_transactions(10)
sim_scaled = scaler.transform(sim_df)

results = []

for i in range(len(sim_scaled)):
    row = sim_scaled[i].reshape(1, -1)
    prob = model.predict_proba(row)[0][1]

    if prob > 0.8:
        decision = "🚨 BLOCK"
    elif prob > 0.5:
        decision = "⚠️ REVIEW"
    else:
        decision = "✅ ALLOW"

    print(f"Transaction {i+1}")
    print(f"Fraud Probability: {prob:.2f}")
    print(f"Decision: {decision}\n")

    results.append(prob)

# =========================
# 9. VISUALIZATION
# =========================

plt.figure()
plt.plot(results)
plt.title("Fraud Probability Over Transactions")
plt.xlabel("Transaction Number")
plt.ylabel("Fraud Probability")
plt.savefig("images/simulation_graph.png")
plt.show()