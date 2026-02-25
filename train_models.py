import pandas as pd
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load dataset (make sure heart.csv is in same folder)
data = pd.read_csv("heart.csv")
# Convert categorical columns to numeric
data = pd.get_dummies(data, drop_first=True)
print(data.columns)



# Split features and target
X = data.drop("HeartDisease", axis=1)
y = data["HeartDisease"]


# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 1️⃣ Logistic Regression
# =========================
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

with open("LogisticRegression.pkl", "wb") as file:
    pickle.dump(lr, file)

# =========================
# 2️⃣ SVM
# =========================
svm = SVC(probability=True)
svm.fit(X_train, y_train)

with open("SVM.pkl", "wb") as file:
    pickle.dump(svm, file)

# =========================
# 3️⃣ Decision Tree
# =========================
tree = DecisionTreeClassifier()
tree.fit(X_train, y_train)

with open("tree.pkl", "wb") as file:
    pickle.dump(tree, file)

# =========================
# 4️⃣ Random Forest
# =========================
rf = RandomForestClassifier()
rf.fit(X_train, y_train)

with open("RandomForest.pkl", "wb") as file:
    pickle.dump(rf, file)

# =========================
# 5️⃣ GridSearch (RandomForest)
# =========================
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid.fit(X_train, y_train)

with open("gridf.pkl", "wb") as file:
    pickle.dump(grid, file)

# =========================
# 6️⃣ Save Predictions CSV
# =========================
predictions = rf.predict(X_test)
pred_df = pd.DataFrame(predictions, columns=["Prediction"])
pred_df.to_csv("PredictedHeart.csv", index=False)

print("All model files created successfully!")
