
import pandas as pd
import matplotlib.pyplot as plt

# Load the saved model results
results = pd.read_csv("data/model_comparison.csv")

# Display the complete results
print("MODEL COMPARISON")
print(results.to_string(index=False))

# Compare balanced accuracy
pivot = results.pivot(
    index="Stock",
    columns="Model",
    values="Balanced Accuracy"
)

print("\nBALANCED ACCURACY COMPARISON")
print(pivot.round(2))

# Plot the comparison
pivot.plot(kind="bar", figsize=(12, 6))

plt.title("Model Performance Across Stocks")
plt.xlabel("Stock")
plt.ylabel("Balanced Accuracy (%)")
plt.xticks(rotation=45)
plt.legend(title="Model")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("data/model_comparison.png", dpi=300)
plt.show()

print("\nChart saved to data/model_comparison.png")
