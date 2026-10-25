
import pandas as pd
import os

# Create the data folder if needed
os.makedirs("data", exist_ok=True)

# List of supported stocks
stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS"
]

for stock in stocks:

    # Create the filename
    filename = f"data/{stock.replace('.', '_')}_indicators.csv"

    # Load the indicator dataset
    data = pd.read_csv(
        filename,
        index_col=0,
        parse_dates=True
    )

    # Closing price five trading days ahead
    data["Future_Close"] = data["Close"].shift(-5)

    # Create UP/DOWN target
    data["Target"] = (
        data["Future_Close"] > data["Close"]
    ).astype(int)

    # Remove rows without a future closing price
    data = data.iloc[:-5].copy()

    # Save the prepared dataset
    output_file = (
        f"data/{stock.replace('.', '_')}_ml_data.csv"
    )
    data.to_csv(output_file)

    print(f"\nStock: {stock}")
    print("Observations:", len(data))
    print("Target distribution:")
    print(data["Target"].value_counts())
    print("Saved:", output_file)

print("\nAll ML datasets prepared successfully!")
