import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("./data/perfume_dataset.csv")

# ── 2. Keep only the columns we need ─────────────────────────────────────────
FEATURES = ["brand", "type", "category", "target_audience"]
TARGET   = "longevity"

df = df[FEATURES + [TARGET]].dropna()

# ── 3. Encode every categorical column with LabelEncoder ─────────────────────
encoders = {}   # we'll save these so app.py can reuse them

for col in FEATURES + [TARGET]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# ── 4. Split into train / test ────────────────────────────────────────────────
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 5. Train a simple Random Forest ──────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── 6. Print accuracy ─────────────────────────────────────────────────────────
preds = model.predict(X_test)
acc   = accuracy_score(y_test, preds)
print(f"✅ Model trained!  Accuracy: {acc:.2%}")

# ── 7. Save model + encoders together ────────────────────────────────────────
joblib.dump({"model": model, "encoders": encoders}, "model.joblib")
print("💾 Saved → model.joblib")