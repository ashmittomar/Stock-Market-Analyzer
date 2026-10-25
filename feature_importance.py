
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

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

all_importance = []

for stock in stocks:
    filename = f"data/{stock.replace('.', '_')}_ml_data.csv"
    data = pd.read_csv(filename, index_col=0, parse_dates=True).sort_index()

    split_index = int(len(data) * 0.8)

    # Keep the same time-based split and gap as model training
    train_data = data.iloc[:split_index - 5]

    X_train = train_data[features]
    y_train = train_data["Target"]

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    importance = pd.DataFrame({
        "Stock": stock,
        "Feature": features,
        "Importance": model.feature_importances_
    })

    all_importance.append(importance)

results = pd.concat(all_importance, ignore_index=True)

# Average importance across all five stocks
average_importance = (
    results.groupby("Feature")["Importance"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAVERAGE FEATURE IMPORTANCE")
print(average_importance.round(4))

average_importance.sort_values().plot(
    kind="barh",
    figsize=(10, 6)
)

plt.title("Average Feature Importance Across Stocks")
plt.xlabel("Importance")
plt.ylabel("Technical Indicator")
plt.tight_layout()

plt.savefig("data/feature_importance.png", dpi=300)
plt.show()

print("\nChart saved to data/feature_importance.png")
