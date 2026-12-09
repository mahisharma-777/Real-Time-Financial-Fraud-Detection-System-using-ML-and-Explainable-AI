from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fraud_detection_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
DATA_PATH = BASE_DIR / "dataset" / "creditcard.csv"

# Load saved model, scaler and dataset
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().reset_index(drop=True)

# Model input features
features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Check dataset columns
required = features + ["Class"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Dataset is missing columns: {missing}")

# Dashboard statistics
total_transactions = len(df)
fraud_count = int((df["Class"] == 1).sum())
legitimate_count = int((df["Class"] == 0).sum())


fraud_rate = fraud_count / total_transactions * 100
total_amount = float(df["Amount"].sum())

# Transaction trend
trend_df = df.copy()
trend_df["TimeBucket"] = (trend_df["Time"] // 3600).astype(int)

trend = (
    trend_df.groupby("TimeBucket")
    .agg(
        transactions=("Class", "size"),
        frauds=("Class", "sum")
    )
    .reset_index()
)

trend_labels = [
    f"Period {int(x) + 1}"
    for x in trend["TimeBucket"]
]

trend_transactions = trend["transactions"].tolist()
trend_frauds = trend["frauds"].tolist()

# Recent dataset transactions
recent = df.tail(8).iloc[::-1]

recent_transactions = []

for row_id, row in recent.iterrows():
    recent_transactions.append({
        "id": int(row_id),
        "amount": float(row["Amount"]),
        "time": float(row["Time"]),
        "actual_class": int(row["Class"])
    })


@app.route("/", methods=["GET", "POST"])
def dashboard():

    prediction = None
    error = None
    selected_id = ""

    if request.method == "POST":

        selected_id = request.form.get(
            "transaction_id", ""
        ).strip()

        try:
            row_id = int(selected_id)

            if row_id < 0 or row_id >= len(df):
                raise ValueError

            # Get all 30 features internally
            transaction = df.iloc[row_id][features]

            model_input = pd.DataFrame(
                [transaction],
                columns=features
            )

            # Scale Time and Amount
            model_input[["Time", "Amount"]] = scaler.transform(
                model_input[["Time", "Amount"]]
            )

            # Predict fraud probability
            fraud_probability = float(
                model.predict_proba(model_input)[0][1]
            )

            predicted_class = int(
                fraud_probability >= 0.5
            )

            prediction = {
                "id": row_id,
                "amount": float(df.iloc[row_id]["Amount"]),
                "time": float(df.iloc[row_id]["Time"]),
                "probability": fraud_probability * 100,
                "label": (
                    "Fraudulent"
                    if predicted_class == 1
                    else "Legitimate"
                ),
                "risk": (
                    "High risk"
                    if predicted_class == 1
                    else "Low risk"
                ),
                "actual": int(df.iloc[row_id]["Class"])
            }

        except (ValueError, TypeError):
            error = (
                "Enter a valid transaction ID "
                "within the available dataset range."
            )

    return render_template(
        "index.html",
        total_transactions=total_transactions,
        fraud_count=fraud_count,
        legitimate_count=legitimate_count,
        fraud_rate=fraud_rate,
        total_amount=total_amount,
        trend_labels=trend_labels,
        trend_transactions=trend_transactions,
        trend_frauds=trend_frauds,
        recent_transactions=recent_transactions,
        prediction=prediction,
        error=error,
        selected_id=selected_id,
        max_id=total_transactions - 1
    )


if __name__ == "__main__":
    app.run(debug=True)