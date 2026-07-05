import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# Load the historical dataset
# -----------------------------
df = pd.read_csv("historical_sales_dataset.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# -----------------------------
# Prepare the data
# -----------------------------
X = df[['Month']]
y = df['Sales']

# -----------------------------
# Create and train the model
# -----------------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Predict future sales
# -----------------------------
future_months = pd.DataFrame({
    'Month': [61, 62, 63, 64, 65, 66]
})

future_months['Predicted_Sales'] = model.predict(future_months)

print("\nFuture Sales Prediction:")
print(future_months)

# -----------------------------
# Save prediction output
# -----------------------------
future_months.to_csv("predicted_sales_output.csv", index=False)

print("\nPrediction saved as predicted_sales_output.csv")

# -----------------------------
# Plot historical data
# -----------------------------
plt.figure(figsize=(10,6))

plt.scatter(df['Month'], df['Sales'], label='Historical Sales')

# Regression line
plt.plot(df['Month'],
         model.predict(X),
         linewidth=2,
         label='Regression Line')

# Future prediction
plt.scatter(future_months['Month'],
            future_months['Predicted_Sales'],
            marker='x',
            s=100,
            label='Future Prediction')

plt.title("Sales Forecast Using Linear Regression")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()

# Save graph
plt.savefig("sales_prediction.png")

# Show graph
plt.show()