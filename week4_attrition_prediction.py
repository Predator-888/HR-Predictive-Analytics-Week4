
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# 1. Load the cleaned HR dataset
# --------------------------------------------------

DATA_FILE = "week1_hr_cleaned_dataset.csv"

df = pd.read_csv(DATA_FILE)

print("Original dataset shape:", df.shape)
print("\nAvailable columns:")
print(df.columns.tolist())

if "Attrition" not in df.columns:
    raise ValueError("The dataset must contain an 'Attrition' column.")

# Standardize target values
df["Attrition"] = df["Attrition"].astype(str).str.strip().str.title()

# Keep only valid target categories
df = df[df["Attrition"].isin(["Yes", "No"])].copy()

# Convert target into binary values
y = df["Attrition"].map({"No": 0, "Yes": 1})

# --------------------------------------------------
# 2. Prepare input features
# --------------------------------------------------

# Exclude the target, identifiers and any target-derived columns
columns_to_drop = [
    "Attrition",
    "AttritionFlag",
    "EmployeeNumber",
    "EmployeeCount",
    "Over18",
    "StandardHours"
]

X = df.drop(
    columns=[col for col in columns_to_drop if col in df.columns],
    errors="ignore"
)

# Remove columns containing only one unique value
constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=False) <= 1
]

X = X.drop(columns=constant_columns)

# Remove rows with missing target values, if any
valid_rows = y.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumber of input features:", X.shape[1])
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("\nTarget distribution:")
print(y.value_counts().rename(index={0: "Stayed", 1: "Left"}))

# --------------------------------------------------
# 3. Split into training and testing datasets
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------------------------
# 4. Preprocessing pipeline
# --------------------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Use stratified cross-validation to preserve class proportions
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# --------------------------------------------------
# 5. Logistic Regression model and tuning
# --------------------------------------------------

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

logistic_grid = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid={
        "classifier__C": [0.01, 0.1, 1, 10]
    },
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

logistic_grid.fit(X_train, y_train)
best_logistic = logistic_grid.best_estimator_

print("\nBest Logistic Regression parameters:")
print(logistic_grid.best_params_)
print("Best cross-validation ROC-AUC:", logistic_grid.best_score_)

# --------------------------------------------------
# 6. Decision Tree model and tuning
# --------------------------------------------------

tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

tree_grid = GridSearchCV(
    estimator=tree_pipeline,
    param_grid={
        "classifier__max_depth": [2, 3, 4, 5, None],
        "classifier__min_samples_split": [2, 10, 20],
        "classifier__min_samples_leaf": [2, 5, 10]
    },
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

tree_grid.fit(X_train, y_train)
best_tree = tree_grid.best_estimator_

print("\nBest Decision Tree parameters:")
print(tree_grid.best_params_)
print("Best cross-validation ROC-AUC:", tree_grid.best_score_)

# --------------------------------------------------
# 7. Evaluate both models on the test dataset
# --------------------------------------------------

models = {
    "Logistic Regression": best_logistic,
    "Decision Tree": best_tree
}

results = []
predictions = {}
probabilities = {}

for model_name, model in models.items():

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    predictions[model_name] = y_pred
    probabilities[model_name] = y_probability

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_probability),
        "PR-AUC": average_precision_score(y_test, y_probability)
    })

    print(f"\nClassification report: {model_name}")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Stayed", "Left"],
        zero_division=0
    ))

    with open(
        f"outputs/{model_name.lower().replace(' ', '_')}_report.txt",
        "w"
    ) as file:
        file.write(classification_report(
            y_test,
            y_pred,
            target_names=["Stayed", "Left"],
            zero_division=0
        ))

# Save model comparison
results_df = pd.DataFrame(results)
results_df.to_csv("outputs/model_comparison.csv", index=False)

print("\nModel comparison:")
print(results_df.round(3).to_string(index=False))

# Select the model with the highest test ROC-AUC
best_model_name = results_df.loc[
    results_df["ROC-AUC"].idxmax(), "Model"
]
best_model = models[best_model_name]

print("\nSelected model based on test ROC-AUC:", best_model_name)

# --------------------------------------------------
# 8. Confusion matrix for the selected model
# --------------------------------------------------

best_predictions = predictions[best_model_name]

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=[0, 1]
)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Left"],
    yticklabels=["Stayed", "Left"]
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. ROC curve for both models
# --------------------------------------------------

plt.figure(figsize=(7, 6))

for model_name in models:
    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities[model_name]
    )
    auc_value = roc_auc_score(
        y_test,
        probabilities[model_name]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Attrition Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/roc_curve.png", dpi=300)
plt.close()

# --------------------------------------------------
# 10. Precision-recall curve
# --------------------------------------------------

plt.figure(figsize=(7, 6))

for model_name in models:
    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities[model_name]
    )
    ap = average_precision_score(
        y_test,
        probabilities[model_name]
    )

    plt.plot(
        recall,
        precision,
        label=f"{model_name} (AP = {ap:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Attrition Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/precision_recall_curve.png", dpi=300)
plt.close()

# --------------------------------------------------
# 11. Save the selected model and its input columns
# --------------------------------------------------

model_package = {
    "model": best_model,
    "model_name": best_model_name,
    "input_columns": X.columns.tolist()
}

joblib.dump(
    model_package,
    "attrition_prediction_model.joblib"
)

# Save test predictions for documentation
prediction_output = X_test.copy()
prediction_output["Actual_Attrition"] = y_test.values
prediction_output["Predicted_Attrition"] = best_predictions
prediction_output["Predicted_Attrition_Probability"] = (
    probabilities[best_model_name]
)

prediction_output.to_csv(
    "outputs/test_set_predictions.csv",
    index=False
)

print("\nCompleted successfully.")
print("Check the outputs folder for evaluation files and charts.")
print("Saved model: attrition_prediction_model.joblib")
