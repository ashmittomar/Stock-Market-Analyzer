
import pandas as pd

data = pd.read_csv(
    "data/RELIANCE_NS_ml_data.csv",
    index_col=0,
    parse_dates=True
)

print("Total observations:", len(data))

print("\nTarget counts:")
print(data["Target"].value_counts())

print("\nTarget percentages:")
print(
    (data["Target"].value_counts(normalize=True) * 100).round(2)
)

print("\nDate range:")
print("Start:", data.index.min())
print("End:", data.index.max())
