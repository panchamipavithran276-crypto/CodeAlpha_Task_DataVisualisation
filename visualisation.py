import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Load dataset (example: Titanic dataset)
df = pd.read_csv("titanic.csv.csv")
print(df.head())


# 1. Bar chart: Survival count
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

# 2. Histogram: Age distribution
sns.histplot(df['Age'].dropna(), bins=30, kde=True)
plt.title("Age Distribution of Passengers")
plt.show()

# 3. Boxplot: Age by Passenger Class
sns.boxplot(x='Pclass', y='Age', data=df)
plt.title("Age Distribution by Passenger Class")
plt.show()

# 4. Heatmap: Correlation matrix
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

sns.countplot(x='Sex', hue='Survived', data=df, palette='Set2')
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.legend(title="Survived")
plt.show()

plt.savefig("survival_by_gender.png")
