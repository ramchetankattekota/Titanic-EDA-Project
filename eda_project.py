import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("titanic.csv")

print("Dataset Shape:", df.shape)

print("\nStatistical Summary:")
print(df.describe())

print("\nCorrelation Matrix:")
print(df[['Survived','Pclass','Age','Fare']].corr())

# Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df['Age'].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# Gender Distribution
plt.figure(figsize=(5,4))
df['Sex'].value_counts().plot(kind='bar')
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

# Survival by Gender
plt.figure(figsize=(5,4))
pd.crosstab(df['Sex'], df['Survived']).plot(kind='bar')
plt.title("Survival by Gender")
plt.show()
