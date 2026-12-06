
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from flask import Flask, jsonify, request, send_from_directory
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Flask configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEBSITE_DIR = os.path.join(BASE_DIR, "website")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(
    __name__,
    static_folder=WEBSITE_DIR,
    static_url_path=""
)


# --------------------------------------------------
# 2. Supported Indian stocks
# Keep these symbols aligned with website/index.html
# --------------------------------------------------

STOCKS = {
    # Popular stocks
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "BHARTIARTL.NS": "Bharti Airtel",
    "ITC.NS": "ITC",
    "LT.NS": "Larsen & Toubro",
    "TATAMOTORS.NS": "Tata Motors",
    "MARUTI.NS": "Maruti Suzuki",

    # Banking and financial services
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "AXISBANK.NS": "Axis Bank",
    "INDUSINDBK.NS": "IndusInd Bank",
    "BANKBARODA.NS": "Bank of Baroda",
    "PNB.NS": "Punjab National Bank",
    "CANBK.NS": "Canara Bank",
    "BAJFINANCE.NS": "Bajaj Finance",
    "BAJAJFINSV.NS": "Bajaj Finserv",
    "SHRIRAMFIN.NS": "Shriram Finance",
    "CHOLAFIN.NS": "Cholamandalam Investment",
    "SBILIFE.NS": "SBI Life Insurance",
    "HDFCLIFE.NS": "HDFC Life Insurance",

    # Information technology
    "HCLTECH.NS": "HCL Technologies",
    "WIPRO.NS": "Wipro",
    "TECHM.NS": "Tech Mahindra",
    "LTIM.NS": "LTIMindtree",
    "PERSISTENT.NS": "Persistent Systems",
    "COFORGE.NS": "Coforge",
    "MPHASIS.NS": "Mphasis",

    # Automobiles
    "M&M.NS": "Mahindra & Mahindra",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "EICHERMOT.NS": "Eicher Motors",
    "TVSMOTOR.NS": "TVS Motor",
    "TMPV.NS": "Tata Motors Passenger Vehicles",

    # Energy, power and infrastructure
    "ONGC.NS": "ONGC",
    "NTPC.NS": "NTPC",
    "POWERGRID.NS": "Power Grid Corporation",
    "ADANIPORTS.NS": "Adani Ports",
    "ADANIENT.NS": "Adani Enterprises",
    "COALINDIA.NS": "Coal India",
    "IOC.NS": "Indian Oil Corporation",
    "BPCL.NS": "Bharat Petroleum",
    "TATAPOWER.NS": "Tata Power",
    "JSWENERGY.NS": "JSW Energy",

    # Consumer goods and retail
    "HINDUNILVR.NS": "Hindustan Unilever",
    "NESTLEIND.NS": "Nestle India",
    "TITAN.NS": "Titan Company",
    "ASIANPAINT.NS": "Asian Paints",
    "TRENT.NS": "Trent",
    "BEL.NS": "Bharat Electronics",
    "DABUR.NS": "Dabur India",
    "GODREJCP.NS": "Godrej Consumer Products",
    "DMART.NS": "Avenue Supermarts",
    "PIDILITIND.NS": "Pidilite Industries",

    # Healthcare and pharmaceuticals
    "SUNPHARMA.NS": "Sun Pharmaceutical",
    "DRREDDY.NS": "Dr. Reddys Laboratories",
    "CIPLA.NS": "Cipla",
    "DIVISLAB.NS": "Divis Laboratories",
    "APOLLOHOSP.NS": "Apollo Hospitals",
    "MAXHEALTH.NS": "Max Healthcare",
    "LUPIN.NS": "Lupin",
    "ZYDUSLIFE.NS": "Zydus Lifesciences",

    # Metals and cement
    "TATASTEEL.NS": "Tata Steel",
    "JSWSTEEL.NS": "JSW Steel",
    "HINDALCO.NS": "Hindalco Industries",
    "VEDL.NS": "Vedanta",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "GRASIM.NS": "Grasim Industries",
    "AMBUJACEM.NS": "Ambuja Cements",

    # Other listed companies
    "INDIGO.NS": "InterGlobe Aviation",
    "ETERNAL.NS": "Eternal",
    "NAUKRI.NS": "Info Edge",
    "IRCTC.NS": "Indian Railway Catering and Tourism",
    "POLYCAB.NS": "Polycab India",
    "HAL.NS": "Hindustan Aeronautics",
    "TRENT.NS": "Trent",
}


# --------------------------------------------------
# 3. Machine-learning configuration
# --------------------------------------------------

FEATURES = [
    "MA20",
    "MA50",
    "Daily_Return",
    "Volatility",
    "RSI",
    "MACD",
    "Signal",
    "Upper_Band",
    "Lower_Band",
]

PREDICTION_DAYS = 5


# --------------------------------------------------
# 4. Technical indicators
# --------------------------------------------------

def calculate_indicators(data):
    """Calculate indicators from historical daily closing prices."""

    df = data.copy()

    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["MA50"] = df["Close"].rolling(window=50).mean()

    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Daily_Return"].rolling(window=20).std()

    # Relative Strength Index (RSI)
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    relative_strength = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + relative_strength))

    # MACD
    ema12 = df["Close"].ewm(
        span=12, adjust=False
    ).mean()

    ema26 = df["Close"].ewm(
        span=26, adjust=False
    ).mean()

    df["MACD"] = ema12 - ema26

    df["Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    # Bollinger Bands
    rolling_std = df["Close"].rolling(window=20).std()

    df["Upper_Band"] = df["MA20"] + (2 * rolling_std)
    df["Lower_Band"] = df["MA20"] - (2 * rolling_std)

    return df


# --------------------------------------------------
# 5. Download historical stock data
# --------------------------------------------------

def download_stock_data(symbol):
    """Download approximately five years of daily stock data."""

    try:
        raw = yf.download(
            symbol,
            period="5y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False
        )

        if raw is None or raw.empty:
            raise ValueError(
                "No historical data was returned for this stock."
            )

        # Handle MultiIndex columns returned by some yfinance versions.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        if "Close" not in raw.columns:
            raise ValueError(
                "The data provider did not return closing prices."
            )

        df = raw[["Close"]].copy()

        df["Close"] = pd.to_numeric(
            df["Close"], errors="coerce"
        )

        df = df.dropna(subset=["Close"])
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        if len(df) < 100:
            raise ValueError(
                "Insufficient historical data to analyze this stock."
            )

        return df

    except Exception as exc:
        raise ValueError(
            f"Could not download data for {symbol}: {exc}"
        ) from exc


# --------------------------------------------------
# 6. Prepare the machine-learning dataset
# --------------------------------------------------

def prepare_ml_data(indicators):
    """
    Target = 1 if closing price after five trading sessions
    is higher than the current closing price; otherwise 0.
    """

    ml_data = indicators.copy()

    future_close = ml_data["Close"].shift(-PREDICTION_DAYS)

    ml_data["Target"] = np.where(
        future_close.notna(),
        (future_close > ml_data["Close"]).astype(float),
        np.nan
    )

    ml_data = ml_data.replace([np.inf, -np.inf], np.nan)

    # Rows without a complete target are excluded from training.
    ml_data = ml_data.dropna(
        subset=FEATURES + ["Target"]
    )

    ml_data["Target"] = ml_data["Target"].astype(int)

    return ml_data


# --------------------------------------------------
# 7. Train and evaluate the model
# --------------------------------------------------

def train_and_predict(indicators):
    """Train a Random Forest model and predict future direction."""

    ml_data = prepare_ml_data(indicators)

    if len(ml_data) < 100:
        raise ValueError(
            "Not enough clean observations to train the model."
        )

    X = ml_data[FEATURES]
    y = ml_data["Target"]

    # Chronological split: earlier data for training,
    # later data for testing. No random shuffle.
    split_index = int(len(ml_data) * 0.80)

    # Leave a gap between train and test to reduce
    # overlap from five-session forward targets.
    gap = PREDICTION_DAYS

    train_end = split_index - gap

    if train_end < 50 or len(ml_data) - split_index < 10:
        raise ValueError(
            "Not enough data for a reliable chronological split."
        )

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data contains only one target class."
        )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Historical holdout evaluation
    test_predictions = model.predict(X_test)

    balanced_accuracy = balanced_accuracy_score(
        y_test, test_predictions
    ) * 100

    # Additional classification metrics calculated on the same
    # chronological holdout set; the model itself is unchanged.
    accuracy = accuracy_score(y_test, test_predictions) * 100
    precision = precision_score(
        y_test, test_predictions, zero_division=0
    ) * 100
    recall = recall_score(
        y_test, test_predictions, zero_division=0
    ) * 100
    f1 = f1_score(
        y_test, test_predictions, zero_division=0
    ) * 100

    probabilities_test = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    roc_auc = (
        roc_auc_score(y_test, probabilities_test) * 100
        if y_test.nunique() == 2 else None
    )
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1]).tolist()

    # Predict direction using the most recent available
    # row with all technical indicators.
    latest_features = indicators[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if latest_features.empty:
        raise ValueError(
            "Unable to calculate the latest technical indicators."
        )

    latest_row = latest_features.iloc[[-1]]

    predicted_class = int(model.predict(latest_row)[0])

    probabilities = model.predict_proba(latest_row)[0]
    class_probabilities = dict(
        zip(model.classes_, probabilities)
    )

    confidence = float(
        class_probabilities.get(predicted_class, 0.0) * 100
    )

    # Feature importance for the website chart
    importance = [
        {
            "feature": feature,
            "importance": round(float(score), 6)
        }
        for feature, score in zip(
            FEATURES, model.feature_importances_
        )
    ]

    importance.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    return {
        "prediction": "UP" if predicted_class == 1 else "DOWN",
        "probability": round(confidence, 2),
        "balanced_accuracy": round(float(balanced_accuracy), 2),
        "accuracy": round(float(accuracy), 2),
        "precision": round(float(precision), 2),
        "recall": round(float(recall), 2),
        "f1_score": round(float(f1), 2),
        "roc_auc": round(float(roc_auc), 2) if roc_auc is not None else None,
        "confusion_matrix": matrix,
        "test_rows": int(len(X_test)),
        "importance": importance,
    }


# --------------------------------------------------
# 8. Prepare JSON-friendly chart history
# --------------------------------------------------

def make_chart_history(indicators, limit=180):
    """Return recent price and indicator data for Plotly."""

    chart_columns = [
        "Close",
        "MA20",
        "MA50",
        "RSI",
        "MACD",
        "Signal",
    ]

    recent = indicators[chart_columns].tail(limit).copy()
    recent = recent.replace([np.inf, -np.inf], np.nan)

    history = []

    for date, row in recent.iterrows():
        history.append({
            "date": date.strftime("%Y-%m-%d"),
            "close": (
                round(float(row["Close"]), 2)
                if pd.notna(row["Close"]) else None
            ),
            "ma20": (
                round(float(row["MA20"]), 2)
                if pd.notna(row["MA20"]) else None
            ),
            "ma50": (
                round(float(row["MA50"]), 2)
                if pd.notna(row["MA50"]) else None
            ),
            "rsi": (
                round(float(row["RSI"]), 2)
                if pd.notna(row["RSI"]) else None
            ),
            "macd": (
                round(float(row["MACD"]), 4)
                if pd.notna(row["MACD"]) else None
            ),
            "signal": (
                round(float(row["Signal"]), 4)
                if pd.notna(row["Signal"]) else None
            ),
        })

    return history


# --------------------------------------------------
# 9. Website routes
# --------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(WEBSITE_DIR, "index.html")


@app.route("/api/stocks")
def get_stocks():
    """Return supported stocks for optional dynamic dropdowns."""

    return jsonify([
        {
            "symbol": symbol,
            "name": name
        }
        for symbol, name in STOCKS.items()
    ])


@app.route("/api/analyze")
def analyze_stock():
    """Analyze the selected stock and return dashboard data."""

    symbol = request.args.get("symbol", "").strip().upper()

    if not symbol:
        return jsonify({
            "error": "Please select a stock symbol."
        }), 400

    if symbol not in STOCKS:
        return jsonify({
            "error": (
                f"Unsupported stock symbol: {symbol}. "
                "Please select a stock from the website dropdown."
            )
        }), 400

    try:
        # Download data dynamically for the selected stock.
        prices = download_stock_data(symbol)

        # Calculate technical indicators.
        indicators = calculate_indicators(prices)

        # Train model, evaluate it, and predict direction.
        prediction_result = train_and_predict(indicators)

        latest = indicators.iloc[-1]

        if len(indicators) >= 2:
            previous_close = float(
                indicators["Close"].iloc[-2]
            )
            current_close = float(latest["Close"])

            daily_return = (
                (current_close - previous_close)
                / previous_close
            ) * 100 if previous_close else 0.0
        else:
            daily_return = 0.0

        volatility = latest["Volatility"]

        if pd.isna(volatility):
            volatility_percent = 0.0
        else:
            # Convert daily standard deviation of returns
            # into a percentage for display.
            volatility_percent = float(volatility) * 100

        rsi_value = latest["RSI"]

        history = make_chart_history(indicators)

        response = {
            "symbol": symbol,
            "name": STOCKS[symbol],

            "price": round(float(latest["Close"]), 2),
            "daily_return": round(float(daily_return), 2),
            "rsi": (
                round(float(rsi_value), 2)
                if pd.notna(rsi_value) else None
            ),
            "volatility": round(volatility_percent, 2),

            "as_of": indicators.index[-1].strftime("%Y-%m-%d"),
            "fetched_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "history": history,

            
            "prediction": prediction_result["prediction"],
            "probability": prediction_result["probability"],

            # Model performance metrics
            "accuracy": prediction_result["accuracy"],
            "balanced_accuracy": prediction_result["balanced_accuracy"],
            "precision": prediction_result["precision"],
            "recall": prediction_result["recall"],
            "f1_score": prediction_result["f1_score"],
            "roc_auc": prediction_result["roc_auc"],
            "confusion_matrix": prediction_result["confusion_matrix"],

            "test_rows": prediction_result["test_rows"],
            "importance": prediction_result["importance"],

            "prediction_horizon_days": PREDICTION_DAYS,

        }

        # Save a copy of the downloaded historical data.
        # This is optional and does not drive stock selection.
        safe_symbol = symbol.replace(".", "_").replace("&", "and")
        output_path = os.path.join(
            DATA_DIR, f"{safe_symbol}_indicators.csv"
        )
        indicators.to_csv(output_path, index_label="Date")

        return jsonify(response)

    except Exception as exc:
        app.logger.exception(
            "Analysis failed for %s", symbol
        )

        return jsonify({
            "error": str(exc)
        }), 500


# --------------------------------------------------
# 10. Start the Flask development server
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
