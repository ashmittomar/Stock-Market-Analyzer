
import pandas as pd
import os

# Create data folder if it doesn't exist
os.makedirs("data", exist_ok=True)

# Load five-year closing prices
closing_prices = pd.read_csv(
    "data/closing_prices.csv",
    index_col=0,
    parse_dates=True
)

# Store indicators for each stock
for stock in closing_prices.columns:

    # Get the closing prices for this stock
    prices = closing_prices[stock].dropna()

    # Create a DataFrame for indicators
    df = pd.DataFrame(index=prices.index)
    df["Close"] = prices

    # Moving averages
    df["MA20"] = prices.rolling(20).mean()
    df["MA50"] = prices.rolling(50).mean()

    # Daily return as a percentage
    df["Daily_Return"] = prices.pct_change() * 100

    # Volatility based on the previous 20 daily returns
    df["Volatility"] = (
        prices.pct_change().rolling(20).std() * 100
    )

    # RSI
    change = prices.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[avg_loss == 0, "RSI"] = 100

    # MACD
    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    # Bollinger Bands
    middle = prices.rolling(20).mean()
    std = prices.rolling(20).std()

    df["Upper_Band"] = middle + (2 * std)
    df["Lower_Band"] = middle - (2 * std)

    # Remove rows where indicators cannot be calculated
    df = df.dropna()

    # Save indicators for this stock
    filename = f"data/{stock.replace('.', '_')}_indicators.csv"
    df.to_csv(filename)

    print(f"\nStock: {stock}")
    print("Rows:", len(df))
    print("Saved:", filename)

print("\nAll five-year indicator datasets created!")
