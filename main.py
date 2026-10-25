
import yfinance as yf
import os

stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

# Create data folder if it does not exist
os.makedirs("data", exist_ok=True)

# Download five years of daily data
data = yf.download(
    stocks,
    period="5y",
    interval="1d",
    group_by="ticker",
    auto_adjust=True
)

# Save the new historical data
data.to_csv("data/multiple_stocks_data.csv")

print("Downloaded data for:", stocks)
print("Dataset shape:", data.shape)
print("Historical data saved successfully!")
