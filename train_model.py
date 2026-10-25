
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)

# Stocks to evaluate
stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

# Features used by the models
features = [
    "MA20",
    "MA50",
    "Daily_Return",
    "Volatility",
    "RSI",
    "MACD",
    "Signal",
    "Upper_Band",
    "Lower_Band"
]

all_results = []

for stock in stocks:

    print("\n" + "=" * 45)
    print("Stock:", stock)
    print("=" * 45)

    # Load the prepared dataset
    filename = f"data/{stock.replace('.', '_')}_ml_data.csv"

    data = pd.read_csv(
        filename,
        index_col=0,
        parse_dates=True
    ).sort_index()

    X = data[features]
    y = data["Target"]

    # Chronological split
    split_index = int(len(data) * 0.8)

    # Leave a 5-row gap to reduce overlap
    X_train = X.iloc[:split_index - 5]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index - 5]
    y_test = y.iloc[split_index:]

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        print("Skipping: training or testing has only one class.")
        continue

    # Baseline model
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    # Scale features for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Logistic Regression
    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(X_train_scaled, y_train)
    logistic_predictions = logistic.predict(X_test_scaled)

    # Random Forest
    forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )

    forest.fit(X_train, y_train)
    forest_predictions = forest.predict(X_test)

    # Evaluate all models
    models = {
        "Baseline": baseline_predictions,
        "Logistic Regression": logistic_predictions,
        "Random Forest": forest_predictions
    }

    for model_name, predictions in models.items():

        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )

        all_results.append({
            "Stock": stock,
            "Model": model_name,
            "Accuracy": round(accuracy * 100, 2),
            "Balanced Accuracy": round(
                balanced_accuracy * 100, 2
            ),
            "Test Rows": len(y_test)
        })

        print(
            f"{model_name}: "
            f"Accuracy = {accuracy:.2%}, "
            f"Balanced Accuracy = {balanced_accuracy:.2%}"
        )

# Save and display all results
results = pd.DataFrame(all_results)

results.to_csv("data/model_comparison.csv", index=False)

print("\nFINAL MODEL COMPARISON")
print(results.to_string(index=False))

print("\nResults saved to data/model_comparison.csv")
