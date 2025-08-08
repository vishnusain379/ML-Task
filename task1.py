import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Generate a sample dataset with missing values in Y
np.random.seed(0)
X = np.random.rand(100, 2)
Y = 3 * X[:, 0] + 2 * X[:, 1] + np.random.randn(100) * 0.1

# Randomly set 20 values in Y to NaN
missing_indices = np.random.choice(100, size=20, replace=False)
Y[missing_indices] = np.nan

# Create a DataFrame
df = pd.DataFrame(X, columns=['X1', 'X2'])
df['Y'] = Y

# 2. Separate rows with and without missing Y
train_data = df[df['Y'].notna()]
missing_data = df[df['Y'].isna()]

# 3. Train Linear Regression on non-missing Y values
model = LinearRegression()
model.fit(train_data[['X1', 'X2']], train_data['Y'])

# 4. Predict missing Y values
predicted_Y = model.predict(missing_data[['X1', 'X2']])

# 5. Fill missing Y values with predictions
df.loc[df['Y'].isna(), 'Y'] = predicted_Y

# 6. Display the updated DataFrame
print("Updated dataset with missing Y values filled:\n")
print(df.head(15))

# Optional: Plot actual vs predicted (for visual check)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=model.predict(train_data[['X1', 'X2']]), y=train_data['Y'], label="Actual vs Predicted")
plt.xlabel("Predicted Y")
plt.ylabel("Actual Y")
plt.title("Actual vs Predicted Y (on non-missing data)")
plt.legend()
plt.grid(True)
plt.show()