import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from feature_engineering import build_preprocessor
from src.utils import (make_model, tune_model, cv_auc, find_best_threshold, evaluate_model,
                       save_model, PLOT_FOLDER, RANDOM_STATE)
from src.explain import show_logistic_weights, plot_logistic_weights, explain_one_booking, sigmoid

def train_simple_logistic_regression(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 1: SIMPLE LOGISTIC REGRESSION (only lead_time)")
    print("=" * 60)
    preprocessor = ColumnTransformer([("num", SimpleImputer(strategy="median"), ["lead_time"])])
    model = make_model(preprocessor, LogisticRegression())
    model.fit(X_train, y_train)

    logreg = model.named_steps["model"]
    w = logreg.coef_[0][0]
    b = logreg.intercept_[0]
    print("Weight w = {:.5f} (per day of lead time)".format(w))
    print("Bias   b = {:.4f}".format(b))
    print("Equation: z = {:.5f} x lead_time + ({:.4f})".format(w, b))
    print("          probability = 1 / (1 + e^-z)")
    print("\nOdds ratio for 1 more day  : e^w = {:.4f}".format(np.exp(w)))
    print("Odds ratio for 100 more days: e^(100w) = {:.2f} -> odds of cancelling x{:.2f}".format(
        np.exp(100 * w), np.exp(100 * w)))

    print("\nPredicted probability of cancel:")
    for days in [0, 30, 100, 200, 365]:
        z = w * days + b
        print("  lead_time = {:>3} days -> z = {:>6.3f} -> probability = {:.3f}".format(days, z, sigmoid(z)))

    # sigmoid curve
    days = np.linspace(0, 600, 300)
    plt.figure(figsize=(8, 5))
    plt.plot(days, sigmoid(w * days + b), color="red", label="model: sigmoid(w x lead_time + b)")
    groups = pd.cut(X_train["lead_time"], bins=range(0, 620, 20))
    actual = y_train.groupby(groups).mean()
    mids = [g.mid for g in actual.index]
    plt.scatter(mids, actual.values, s=15, label="actual cancel rate (train)")
    plt.xlabel("lead time (days)")
    plt.ylabel("probability of cancel")
    plt.title("Simple Logistic Regression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "simple_logistic_regression_sigmoid.png"))
    plt.close()

    cv_score = cv_auc(model, X_train, y_train)
    threshold = find_best_threshold(model, X_train, y_train)
    evaluate_model("Simple Logistic Regression", model, X_train, X_test, y_train, y_test, threshold, cv_score)
    save_model(model, threshold, "simple_logistic_regression.pkl")
    return model

def train_logistic_regression(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 2: LOGISTIC REGRESSION (all features, default settings)")
    print("=" * 60)

    model = make_model(build_preprocessor(), LogisticRegression(max_iter=2000))
    model.fit(X_train, y_train)

    coef = show_logistic_weights(model)
    plot_logistic_weights("Logistic Regression", coef)
    explain_one_booking(model, X_test, y_test, index=0)

    cv_score = cv_auc(model, X_train, y_train)
    threshold = find_best_threshold(model, X_train, y_train)
    evaluate_model("Logistic Regression", model, X_train, X_test, y_train, y_test, threshold, cv_score)
    save_model(model, threshold, "logistic_regression.pkl")
    return model

def train_logistic_regression_tuned(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 3: LOGISTIC REGRESSION (tuned: C, L1/L2, class_weight)")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       LogisticRegression(solver="liblinear", max_iter=2000, random_state=RANDOM_STATE))
    param_grid = {
        "model__C": [0.01, 0.1, 1, 10],
        "model__l1_ratio": [0, 1],
        "model__class_weight": [None, "balanced"],
    }
    grid = tune_model("Logistic Regression (tuned)", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_

    coef = show_logistic_weights(best_model)
    plot_logistic_weights("Logistic Regression (tuned)", coef)

    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Logistic Regression (tuned)", best_model, X_train, X_test, y_train, y_test,
                   threshold, grid.best_score_)
    save_model(best_model, threshold, "logistic_regression_tuned.pkl")
    return best_model
