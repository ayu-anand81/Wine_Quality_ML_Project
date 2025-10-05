# TOP OF YOUR main.py FILE (ONLY HERE!)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier  # Keep this one here
from sklearn.metrics import accuracy_score           # Keep this one here

# ... rest of your code ...

# Use the full path here.
# Note the use of R' before the path to handle Windows backslashes
full_path = r'C:\vscode\Python\ml_project.py\winequality-red.csv'

df = pd.read_csv(full_path, sep=';')

# Now, let's try the head() command to check the load!
print(df.head())

print(df.info())

import pandas as pd
import numpy as np # (we added this in the last block)
from sklearn.model_selection import train_test_split # (we added this in the last block)

# 1. Loading the Data (Your successful step)
full_path = r'C:\vscode\Python\ml_project.py\winequality-red.csv' # (Your custom path)
df = pd.read_csv(full_path, sep=';')

# 2. Data Preparation Code (The last block I sent you)
df['good_quality'] = np.where(df['quality'] > 5, 1, 0)
X = df.drop(['quality', 'good_quality'], axis=1)
y = df['good_quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Initialize the Model (We chose a simple, powerful model)
model = RandomForestClassifier(random_state=42)

# 2. Train the Model (This is the "learning" step!)
print("Training the model...")
model.fit(X_train, y_train)

# 3. Predict on the Test Data
y_pred = model.predict(X_test)

# 4. Evaluate Performance (How accurate is it?)
accuracy = accuracy_score(y_test, y_pred)

print("-" * 30) # Prints a line for a clean look
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("-" * 30)


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- Step 6: Hyperparameter Tuning (Attempt to improve accuracy) ---
print("\nRetraining the model with n_estimators=500...")

# 1. Initialize the Model with a higher number of trees (500 instead of the default)
tuned_model = RandomForestClassifier(n_estimators=500, random_state=42)

# 2. Train the Model
tuned_model.fit(X_train, y_train)

# 3. Predict on the Test Data
y_pred_tuned = tuned_model.predict(X_test)

# 4. Evaluate Performance
accuracy_tuned = accuracy_score(y_test, y_pred_tuned)

print("-" * 30)
print(f"New Model Accuracy: {accuracy_tuned * 100:.2f}%")
print("-" * 30)
