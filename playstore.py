# ================================
# Google Play Store Apps EDA
# ================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("googleplaystore.csv")

print("Dataset Loaded Successfully")
print(df.head())
print(df.info())

# -------------------------------
# Remove problematic row
# -------------------------------
df.drop(10472, axis=0, inplace=True)

# -------------------------------
# Convert Reviews to numeric
# -------------------------------
df['Reviews'] = df['Reviews'].astype(int)

# -------------------------------
# Convert Size column to bytes
# -------------------------------
def convert_size(size):
    if isinstance(size, str):
        if 'M' in size:
            return float(size.replace('M', '')) * 1024 * 1024
        elif 'k' in size:
            return float(size.replace('k', '')) * 1024
        elif 'Varies with device' in size:
            return np.nan
    return size

df['Size_in_bytes'] = df['Size'].apply(convert_size)
df['Size_MB'] = df['Size_in_bytes'] / (1024 * 1024)

# -------------------------------
# Clean Installs column
# -------------------------------
df['Installs'] = df['Installs'].str.replace('+', '').str.replace(',', '')
df['Installs'] = df['Installs'].astype(int)

# Create Install Categories
bins = [-1, 0, 10, 1000, 10000, 100000, 1000000, 10000000, 10000000000]
labels = ['no', 'Very low', 'Low', 'Moderate', 'More than moderate', 'High', 'Very High', 'Top Notch']
df['Installs_category'] = pd.cut(df['Installs'], bins=bins, labels=labels)

# -------------------------------
# Clean Price column
# -------------------------------
df['Price'] = df['Price'].str.replace('$', '')
df['Price'] = df['Price'].astype(float)

# -------------------------------
# Handle Missing Values
# -------------------------------
df.dropna(subset=['Current Ver', 'Android Ver', 'Category', 'Type', 'Genres'], inplace=True)

# Fill missing ratings based on Install category
rating_fill = df.groupby('Installs_category')['Rating'].mean()

for cat in rating_fill.index:
    df.loc[(df['Installs_category'] == cat) & (df['Rating'].isnull()), 'Rating'] = rating_fill[cat]

# -------------------------------
# Remove Duplicates
# -------------------------------
df.drop_duplicates(inplace=True)

print("\nCleaned Dataset Shape:", df.shape)

# -------------------------------
# Correlation Analysis
# -------------------------------
numeric_cols = ['Rating', 'Reviews', 'Size_in_bytes', 'Installs', 'Price', 'Size_MB']
corr = df[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Pearson Correlation
pearson_r, _ = stats.pearsonr(df['Reviews'], df['Installs'])
print(f"Pearson Correlation (Reviews vs Installs): {pearson_r:.4f}")

# -------------------------------
# Visualizations
# -------------------------------

# Rating Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Rating'], kde=True)
plt.title("Distribution of App Ratings")
plt.show()

# Apps per Category
plt.figure(figsize=(10, 8))
df['Category'].value_counts().head(10).plot(kind='barh')
plt.title("Top 10 App Categories")
plt.show()

# Reviews vs Installs (Log Scale)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=np.log10(df['Reviews']+1), y=np.log10(df['Installs']+1))
plt.xlabel("Log Reviews")
plt.ylabel("Log Installs")
plt.title("Reviews vs Installs")
plt.show()

# -------------------------------
# Insights
# -------------------------------

print("\nTop Categories by Number of Apps:")
print(df['Category'].value_counts().head(5))

print("\nTop Categories by Total Installs:")
print(df.groupby('Category')['Installs'].sum().sort_values(ascending=False).head(5))

print("\nTop Categories by Reviews:")
print(df.groupby('Category')['Reviews'].sum().sort_values(ascending=False).head(5))

print("\nTop Categories by Average Rating:")
print(df.groupby('Category')['Rating'].mean().sort_values(ascending=False).head(5))

print("\nEDA Completed Successfully")

