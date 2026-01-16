from sklearn.tree import DecisionTreeClassifier
import joblib

X = [
    [0.9, 0.1],  # high danger
    [0.8, 0.2],
    [0.1, 0.9],  # safe
    [0.2, 0.8]
]

y = [
    1,  # emergency
    1,
    0,  # safe
    0
]

model = DecisionTreeClassifier()
model.fit(X, y)

joblib.dump(model, "models/safety_decision_tree.pkl")
