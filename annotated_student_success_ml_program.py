"""
Annotated Python Program for Final Project
Project: Predicting Student Success in Mathematics Using Machine Learning
Author: Bailey Reisinger

Purpose:
This program uses machine learning to predict whether a student will pass or fail
mathematics. The target variable is created from the final grade G3. A student is
classified as passing if G3 is 10 or higher and failing if G3 is below 10.

Machine learning methods used:
1. Logistic Regression
2. Decision Tree Classifier

Why these methods were chosen:
Logistic regression is useful because the final outcome is binary: pass or fail.
It also provides coefficients, which help explain how each variable relates to the
probability of passing. Decision trees were also included because they are easy to
interpret and can show rule-based patterns in student success, such as how prior
grades, failures, absences, and study time may lead to different outcomes.

Two versions of the model are tested:
1. Models with G1 and G2 included. These models use prior grades and are expected
to perform better because previous academic performance is usually a strong
predictor of final performance.
2. Early-warning models without G1 and G2. These models are less accurate, but
more useful earlier in the semester because they rely on background and behavior
variables instead of prior grade outcomes.
"""

# ------------------------------------------------------------
# 1. Import needed libraries
# ------------------------------------------------------------
# pandas is used for loading and organizing the dataset.
# numpy is included for numerical work, although this project mostly relies on pandas and scikit-learn.
# scikit-learn provides the machine learning tools for splitting data, training models, and evaluating results.

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# ------------------------------------------------------------
# 2. Load the dataset
# ------------------------------------------------------------
# The dataset comes from the UCI Student Performance dataset.
# The file uses semicolons as separators, so sep=";" is required.
# The file student-mat.csv should be saved in the same folder as this Python program.
# Loading the data is the first step because the model needs structured student information
# before it can learn patterns related to passing or failing math.

df = pd.read_csv("student-mat.csv", sep=";")


# ------------------------------------------------------------
# 3. Create the binary outcome variable
# ------------------------------------------------------------
# The original dataset includes G3, which is the student's final math grade.
# Since this project is a classification problem, G3 is converted into a binary outcome.
# A final grade of 10 or higher is labeled as 1, meaning the student passed.
# A final grade below 10 is labeled as 0, meaning the student failed.
# This step is important because logistic regression and decision trees need a clear target variable.

df["pass"] = (df["G3"] >= 10).astype(int)


# ------------------------------------------------------------
# 4. Convert selected categorical variables into numbers
# ------------------------------------------------------------
# Machine learning models cannot directly interpret words like "yes" and "no."
# The variables higher and internet are converted into 1 and 0.
# higher shows whether the student wants to pursue higher education.
# internet shows whether the student has internet access at home.
# These variables may matter because motivation and access to resources can affect academic success.

df["higher"] = df["higher"].map({"yes": 1, "no": 0})
df["internet"] = df["internet"].map({"yes": 1, "no": 0})


# ------------------------------------------------------------
# 5. Define the feature sets
# ------------------------------------------------------------
# Features are the independent variables used to predict whether a student passes.
# Two feature sets are created because the project compares prediction accuracy with and without prior grades.

# This feature set includes G1 and G2, which are previous grade-period scores.
# These variables are expected to improve prediction because past performance is usually closely related
# to final course performance.
features_with_grades = [
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "Medu",
    "Fedu",
    "higher",
    "internet"
]

# This feature set excludes G1 and G2.
# The purpose is to simulate an early-warning model that could be used before major grades are available.
# This model may be less accurate, but it is useful because it can help educators identify students earlier.
features_early = [
    "studytime",
    "failures",
    "absences",
    "Medu",
    "Fedu",
    "higher",
    "internet"
]

# X contains the predictor variables, and y contains the outcome being predicted.
X_with = df[features_with_grades]
X_early = df[features_early]
y = df["pass"]


# ------------------------------------------------------------
# 6. Split the data into training and testing sets
# ------------------------------------------------------------
# The training data is used to teach the model patterns in the data.
# The testing data is held back so the model can be evaluated on students it has not already seen.
# test_size=0.30 means 30% of the data is used for testing and 70% is used for training.
# random_state=42 makes the split reproducible, so the same results can be generated again.
# stratify=y keeps the pass/fail balance similar in both the training and testing groups.

X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_with,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
    X_early,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# ------------------------------------------------------------
# 7. Train the machine learning models
# ------------------------------------------------------------
# Four models are trained so their performance can be compared.
# Logistic regression is included because it is a strong choice for a binary pass/fail outcome.
# Decision trees are included because they are easier to explain and can capture rule-based patterns.

# Logistic Regression with G1 and G2 included.
# max_iter=1000 gives the model enough iterations to converge.
logit_with = LogisticRegression(max_iter=1000)
logit_with.fit(X_train_w, y_train_w)

# Decision Tree with G1 and G2 included.
# max_depth=4 limits how complex the tree can become.
# This helps reduce overfitting, which happens when a model memorizes the training data instead of learning general patterns.
tree_with = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_with.fit(X_train_w, y_train_w)

# Logistic Regression early-warning model without G1 and G2.
# This model is designed to test whether student risk can be predicted earlier in the course.
logit_early = LogisticRegression(max_iter=1000)
logit_early.fit(X_train_e, y_train_e)

# Decision Tree early-warning model without G1 and G2.
# This gives a second early-warning comparison model using the same non-grade variables.
tree_early = DecisionTreeClassifier(max_depth=4, random_state=42)
tree_early.fit(X_train_e, y_train_e)


# ------------------------------------------------------------
# 8. Make predictions on the testing data
# ------------------------------------------------------------
# predict() gives the final class prediction: 0 for fail or 1 for pass.
# predict_proba() gives the probability that a student will pass.
# The probabilities are needed for ROC-AUC, which evaluates how well the model separates passing and failing students.

pred_logit_with = logit_with.predict(X_test_w)
prob_logit_with = logit_with.predict_proba(X_test_w)[:, 1]

pred_tree_with = tree_with.predict(X_test_w)
prob_tree_with = tree_with.predict_proba(X_test_w)[:, 1]

pred_logit_early = logit_early.predict(X_test_e)
prob_logit_early = logit_early.predict_proba(X_test_e)[:, 1]

pred_tree_early = tree_early.predict(X_test_e)
prob_tree_early = tree_early.predict_proba(X_test_e)[:, 1]


# ------------------------------------------------------------
# 9. Create an evaluation function
# ------------------------------------------------------------
# This function prints the same performance metrics for each model.
# Accuracy shows the overall percentage of correct predictions.
# ROC-AUC shows how well the model distinguishes between pass and fail outcomes.
# The confusion matrix shows correct and incorrect classifications in more detail.
# The classification report includes precision, recall, and F1-score.
# These outputs help determine which model is most useful for the final project.

def evaluate_model(name, y_true, y_pred, y_prob):
    print(f"\n{name}")
    print("-" * 50)
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
    print("ROC-AUC:", round(roc_auc_score(y_true, y_prob), 3))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))


# ------------------------------------------------------------
# 10. Print model results
# ------------------------------------------------------------
# Each model is evaluated using the same function so the results are consistent.
# Comparing the models helps answer the main project question:
# Can machine learning predict whether students will pass or fail mathematics?
# It also shows the tradeoff between accuracy and early intervention.

evaluate_model(
    "Logistic Regression with G1 and G2",
    y_test_w,
    pred_logit_with,
    prob_logit_with
)

evaluate_model(
    "Decision Tree with G1 and G2",
    y_test_w,
    pred_tree_with,
    prob_tree_with
)

evaluate_model(
    "Logistic Regression Early-Warning Model",
    y_test_e,
    pred_logit_early,
    prob_logit_early
)

evaluate_model(
    "Decision Tree Early-Warning Model",
    y_test_e,
    pred_tree_early,
    prob_tree_early
)


# ------------------------------------------------------------
# 11. Create a model comparison table
# ------------------------------------------------------------
# This table summarizes the main performance results in one place.
# It is helpful for the final paper because it can be copied into the results section.
# In general, a higher accuracy and higher ROC-AUC indicate better model performance.

results_table = pd.DataFrame({
    "Model": [
        "Logistic Regression with G1 and G2",
        "Decision Tree with G1 and G2",
        "Logistic Regression Early-Warning Model",
        "Decision Tree Early-Warning Model"
    ],
    "Accuracy": [
        round(accuracy_score(y_test_w, pred_logit_with), 3),
        round(accuracy_score(y_test_w, pred_tree_with), 3),
        round(accuracy_score(y_test_e, pred_logit_early), 3),
        round(accuracy_score(y_test_e, pred_tree_early), 3)
    ],
    "ROC_AUC": [
        round(roc_auc_score(y_test_w, prob_logit_with), 3),
        round(roc_auc_score(y_test_w, prob_tree_with), 3),
        round(roc_auc_score(y_test_e, prob_logit_early), 3),
        round(roc_auc_score(y_test_e, prob_tree_early), 3)
    ]
})

print("\nModel Performance Comparison")
print(results_table)


# ------------------------------------------------------------
# 12. Show logistic regression coefficients
# ------------------------------------------------------------
# Coefficients explain the direction and strength of each predictor in the logistic regression model.
# Positive coefficients mean the variable is associated with a higher probability of passing.
# Negative coefficients mean the variable is associated with a lower probability of passing.
# This supports the interpretation part of the final project because it explains which factors matter most.

coef_table = pd.DataFrame({
    "Feature": features_with_grades,
    "Coefficient": logit_with.coef_[0]
}).sort_values(by="Coefficient", ascending=False)

print("\nLogistic Regression Coefficients")
print(coef_table)


# ------------------------------------------------------------
# 13. Final interpretation note
# ------------------------------------------------------------
# Based on the expected project results, the logistic regression model with G1 and G2
# should perform best because prior grades are strong predictors of final success.
# However, the early-warning models are still valuable because they can identify risk earlier,
# giving schools time to provide tutoring, attendance support, or other interventions.

print("\nInterpretation:")
print("The models with G1 and G2 are expected to perform better because prior grades strongly predict final math performance.")
print("The early-warning models may be less accurate, but they are useful because they can help identify at-risk students earlier.")
