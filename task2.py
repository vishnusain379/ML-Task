import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Generate Dataset with Missing Y values
np.random.seed(0)
X = np.random.rand(100, 2)
Y = 3*X[:, 0] + 2*X[:, 1] + np.random.randn(100) * 0.1
Y[::10] = np.nan  # every 10th value missing

df = pd.DataFrame(X, columns=["Feature1", "Feature2"])
df["Y"] = Y

# 2. Imputation Techniques
mean_imputed = df["Y"].fillna(df["Y"].mean())
median_imputed = df["Y"].fillna(df["Y"].median())
mode_imputed = df["Y"].fillna(df["Y"].mode()[0])

# 3. KNN Imputation
knn_imputer = KNNImputer(n_neighbors=3)
df_knn = df.copy()
df_knn_imputed = knn_imputer.fit_transform(df_knn)
df_knn_imputed = pd.DataFrame(df_knn_imputed, columns=df.columns)

# 4. Linear Regression Imputation
train_data = df[df["Y"].notnull()]
missing_data = df[df["Y"].isnull()]
reg = LinearRegression()
reg.fit(train_data[["Feature1", "Feature2"]], train_data["Y"])
predicted_y = reg.predict(missing_data[["Feature1", "Feature2"]])
df_lr = df.copy()
df_lr.loc[df_lr["Y"].isnull(), "Y"] = predicted_y

# 5. Compare with Visualization
plt.figure(figsize=(12, 6))
sns.kdeplot(df["Y"], label="Original (with missing)", color='gray')
sns.kdeplot(mean_imputed, label="Mean Imputed")
sns.kdeplot(median_imputed, label="Median Imputed")
sns.kdeplot(mode_imputed, label="Mode Imputed")
sns.kdeplot(df_knn_imputed["Y"], label="KNN Imputed")
sns.kdeplot(df_lr["Y"], label="Linear Regression Imputed")
plt.title("Comparison of Target Variable Imputation Methods")
plt.legend()
plt.tight_layout()
plt.savefig("imputation_comparison.png")




git init
git add .
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/vishnusain379/ML-Task.git
git push -u origin main