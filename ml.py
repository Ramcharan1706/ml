import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

np.random.seed(42)

num_samples = 1000
data = {
    'Quantity': np.random.randint(1, 50, size=num_samples),
    'UnitPrice': np.round(np.random.uniform(0.5, 20.0, size=num_samples), 2),
    'Country': np.random.choice(['United Kingdom', 'Germany', 'France', 'EIRE', 'Spain'], 
                                 size=num_samples, p=[0.7, 0.1, 0.05, 0.05, 0.1])
}
df = pd.DataFrame(data)
print("--- Step 1: Loading Dataset ---")
print(df.head(), "\n")

print("--- Step 2: Handling Missing Values ---")
print("Missing values per column before handling:\n", df.isnull().sum())
df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
df['UnitPrice'] = df['UnitPrice'].fillna(df['UnitPrice'].median())
df['Country'] = df['Country'].fillna(df['Country'].mode()[0])
print("Missing values handled.\n")

print("--- Step 3: Encoding Categorical Columns ---")
df['Is_UK'] = df['Country'].apply(lambda x: 1 if x == 'United Kingdom' else 0)

le = LabelEncoder()
df['Country_Encoded'] = le.fit_transform(df['Country'])

X = df[['Quantity', 'UnitPrice']]
y = df['Is_UK']

print(f"Features shape: {X.shape}, Target shape: {y.shape}\n")

print("--- Step 4: Visualizing Customer Data ---")
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.countplot(data=df, x='Country', order=df['Country'].value_counts().index, palette='viridis')
plt.title('Customer Distribution by Country')
plt.xticks(rotation=45)
plt.ylabel('Transaction Count')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='Quantity', y='UnitPrice', hue='Is_UK', alpha=0.7, palette='coolwarm')
plt.title('Quantity vs Unit Price')

plt.tight_layout()
plt.show()

print("--- Step 5: Splitting Data ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples\n")

print("--- Steps 6, 7, 8: Training Models ---")
log_reg = LogisticRegression()
dec_tree = DecisionTreeClassifier(max_depth=5, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)

log_reg.fit(X_train_scaled, y_train)
dec_tree.fit(X_train, y_train)
knn.fit(X_train_scaled, y_train)

print("All models trained successfully.\n")

print("--- Step 9: Evaluating Models ---")
models = {
    'Logistic Regression': (log_reg, X_test_scaled),
    'Decision Tree': (dec_tree, X_test),
    'K-Nearest Neighbors': (knn, X_test_scaled)
}

accuracy_results = {}
confusion_matrices = {}

for name, (model, X_data) in models.items():
    y_pred = model.predict(X_data)
    
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    accuracy_results[name] = acc
    confusion_matrices[name] = cm
    
    print(f"=== {name} ===")
    print(f"Accuracy Score: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(classification_report(y_test, y_pred, zero_division=0))
    print("-" * 30)

print("\n--- Step 10: Visualizing Performance Comparison ---")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.barplot(x=list(accuracy_results.keys()), y=list(accuracy_results.values()), ax=axes[0, 0], palette='magma')
axes[0, 0].set_title('Model Accuracy Comparison')
axes[0, 0].set_ylim(0, 1.0)
axes[0, 0].set_ylabel('Accuracy Score')
for i, v in enumerate(accuracy_results.values()):
    axes[0, 0].text(i, v + 0.02, f"{v:.2%}", ha='center', fontweight='bold')

for ax, (name, cm) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], confusion_matrices.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                xticklabels=['International', 'UK'], yticklabels=['International', 'UK'])
    ax.set_title(f'{name} Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.show()
