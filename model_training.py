import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv(r"C:\code\Projects\LungCancerProject\Model_training\Lung_Cancer_balanced.csv")

# Convert target
data['LUNG_CANCER'] = data['LUNG_CANCER'].map({'YES':1, 'NO':0})

# Select features (same as Django)
X = data[['AGE','SMOKING','ANXIETY','CHRONIC DISEASE',
          'FATIGUE ','WHEEZING','COUGHING','CHEST PAIN']]

# 🔥 FIX: Convert 1/2 → 0/1
for col in X.columns:
    if col != "AGE":
        X[col] = X[col].replace({1:0, 2:1})

y = data['LUNG_CANCER']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Better model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("lung_model.pkl", "wb"))

print("Model trained correctly ✅")