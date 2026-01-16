import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load data
data = pd.read_csv("data/decision_data.csv")

X = data[["person", "helmet", "fire"]]
y = data["label"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, "models/decision_tree.pkl")

print("✅ Decision Tree trained & saved")
