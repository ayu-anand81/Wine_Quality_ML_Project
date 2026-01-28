import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Loading the Data
full_path = r'C:\vscode\Project 1\ml_project.py\winequality-red.csv'
df = pd.read_csv(full_path, sep=';')

# Check the data
print(df.head())
print(df.info())

# 2. Data Preparation
df['good_quality'] = np.where(df['quality'] > 5, 1, 0)
X = df.drop(['quality', 'good_quality'], axis=1)
y = df['good_quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# 3. Train Model
model = RandomForestClassifier(random_state=42)
print("\nTraining the model...")
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("-" * 30)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("-" * 30)

# 5. Hyperparameter Tuning
print("\nRetraining with n_estimators=500...")
tuned_model = RandomForestClassifier(n_estimators=500, random_state=42)
tuned_model.fit(X_train, y_train)
y_pred_tuned = tuned_model.predict(X_test)
accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
print("-" * 30)
print(f"Tuned Model Accuracy: {accuracy_tuned * 100:.2f}%")
print("-" * 30)

