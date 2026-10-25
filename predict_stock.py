
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

STOCKS = {
    "1": ("RELIANCE.NS", "Reliance Industries"),
    "2": ("TCS.NS", "TCS"),
    "3": ("INFY.NS", "Infosys"),
    "4": ("HDFCBANK.NS", "HDFC Bank"),
    "5": ("ICICIBANK.NS", "ICICI Bank")
}

FEATURES = [
    "MA20", "MA50", "Daily_Return", "Volatility",
    "RSI", "MACD", "Signal", "Upper_Band", "Lower_Band"
]


def main():
    print("\n===== STOCK MARKET TREND PREDICTOR =====")

    for key, (symbol, name) in STOCKS.items():
        print(f"{key}. {name} ({symbol})")

    choice = input("\nSelect a stock (1-5): ").strip()

    if choice not in STOCKS:
        print("Invalid choice. Please select a number from 1 to 5.")
        return

    symbol, name = STOCKS[choice]

    ml_file = f"data/{symbol.replace('.', '_')}_ml_data.csv"
    indicator_file = f"data/{symbol.replace('.', '_')}_indicators.csv"

    try:
        training_data = pd.read_csv(
            ml_file, index_col=0, parse_dates=True
        ).sort_index()

        latest_data = pd.read_csv(
            indicator_file, index_col=0, parse_dates=True
        ).sort_index()

    except FileNotFoundError as error:
        print(f"Required data file not found: {error.filename}")
        print("Run clean_data.py, indicators.py and prepare_data.py first.")
        return

    # Remove rows with missing values in required columns
    training_data = training_data.dropna(
        subset=FEATURES + ["Target"]
    )

    latest_data = latest_data.dropna(subset=FEATURES)

    if len(training_data) < 100 or latest_data.empty:
        print("Not enough valid data to train or make a prediction.")
        return

    # Use chronological training data, leaving a five-row gap
    split_index = int(len(training_data) * 0.8)
    train_data = training_data.iloc[:split_index - 5]

    if train_data["Target"].nunique() < 2:
        print("Training data must contain both UP and DOWN classes.")
        return

    X_train = train_data[FEATURES]
    y_train = train_data["Target"]

    # Train the final model on the available training portion
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    # Evaluate on a later period that was not used for training
    test_data = training_data.iloc[split_index:]

    print(f"\nStock: {name}")

    if not test_data.empty and test_data["Target"].nunique() == 2:
        predictions = model.predict(test_data[FEATURES])
        score = balanced_accuracy_score(
            test_data["Target"], predictions
        )
        print(f"Holdout balanced accuracy: {score * 100:.2f}%")
        print("(Historical test result, not a guarantee of future performance.)")

    # Predict using the latest available indicators
    latest_row = latest_data.iloc[[-1]]
    prediction = int(model.predict(latest_row[FEATURES])[0])

    probabilities = model.predict_proba(latest_row[FEATURES])[0]
    class_probabilities = dict(zip(model.classes_, probabilities))
    probability = class_probabilities.get(prediction, 0.0) * 100

    latest_date = latest_row.index[-1].strftime("%d %b %Y")
    latest_close = latest_row["Close"].iloc[0]

    print("\n===== PREDICTION RESULT =====")
    print(f"Latest data date: {latest_date}")
    print(f"Latest adjusted close: {latest_close:.2f}")
    print("Forecast horizon: Next 5 trading days")
    print(f"Predicted direction: {'UP' if prediction == 1 else 'DOWN'}")
    print(f"Model probability for predicted class: {probability:.2f}%")
    print("\nThis is an experimental model prediction, not a guaranteed return.")


if __name__ == "__main__":
    main()
