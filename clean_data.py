
import pandas as pd
import os

# Load the newly downloaded data
data = pd.read_csv(
    "data/multiple_stocks_data.csv",
    header=[0, 1],
    index_col=0,
    parse_dates=True
)

print("Original dataset shape:", data.shape)

# Sort dates from oldest to newest
data = data.sort_index()

# Remove duplicate dates, if any
data = data[~data.index.duplicated(keep="last")]

# Select closing prices for each stock
closing_prices = data.xs("Close", axis=1, level=1)

# Save the closing prices separately
closing_prices.to_csv("data/closing_prices.csv")

print("\nClosing prices shape:", closing_prices.shape)
print("\nMissing values in closing prices:")
print(closing_prices.isnull().sum())

print("\nClosing prices saved successfully!")
