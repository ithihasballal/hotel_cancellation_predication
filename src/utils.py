import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

import warnings
warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODEL_FOLDER = "models"
PLOT_FOLDER = "outputs/model_plots"
RESULT_FOLDER = "outputs/results"

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

sns.set_style("whitegrid")

results = []

CV = TimeSeriesSplit(n_splits=5)


def load_data():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv")["is_canceled"]
    y_test = pd.read_csv("data/processed/y_test.csv")["is_canceled"]
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)
    return X_train, X_test, y_train, y_test


def make_model(preprocessor, model):
    # preprocessing + model in one Pipeline -> preprocessing is fitted only on training data
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def get_feature_names(model):
    return model.named_steps["preprocessor"].get_feature_names_out()


def file_name(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def tune_model(name, model, param_grid, X_train, y_train):
    grid = GridSearchCV(model, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    total = len(grid.cv_results_["params"])
    print("Tried", total, "combinations x 5 folds =", total * 5, "fits")
    print("Best parameters:", grid.best_params_)
    print("Best CV ROC-AUC: {:.4f}".format(grid.best_score_))
    return grid


def tune_model_random(name, model, param_grid, X_train, y_train, n_iter=10):
    search = RandomizedSearchCV(model, param_grid, n_iter=n_iter, cv=CV, scoring="roc_auc",
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    print("Tried", n_iter, "random combinations x 5 folds =", n_iter * 5, "fits")
    print("Best parameters:", search.best_params_)
    print("Best CV ROC-AUC: {:.4f}".format(search.best_score_))
    return search


def cv_auc(model, X_train, y_train):
    # CV ROC-AUC for a model without tuning
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(model, X_train, y_train, cv=CV, scoring="roc_auc", n_jobs=-1)
    print("5-fold time CV ROC-AUC: {:.4f} (+/- {:.4f})".format(scores.mean(), scores.std()))
    return scores.mean()

def find_best_threshold(model, X_train, y_train):
    cut = int(len(X_train) * 0.8)
    temp_model = clone(model)
    temp_model.fit(X_train.iloc[:cut], y_train.iloc[:cut])
    val_proba = temp_model.predict_proba(X_train.iloc[cut:])[:, 1]
    y_val = y_train.iloc[cut:]

    thresholds = np.arange(0.10, 0.91, 0.01)
    f1_scores = [f1_score(y_val, val_proba >= t) for t in thresholds]
    best = thresholds[int(np.argmax(f1_scores))]
    print("Best threshold on validation data: {:.2f} (F1 {:.3f}, at 0.50 F1 was {:.3f})".format(
        best, max(f1_scores), f1_score(y_val, val_proba >= 0.5)))
    return round(float(best), 2)


def plot_threshold(name, model, X_test, y_test, best_threshold):
    # how precision, recall and F1 change with the threshold (for understanding)
    proba = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(0.05, 0.96, 0.01)
    precision = [precision_score(y_test, proba >= t, zero_division=0) for t in thresholds]
    recall = [recall_score(y_test, proba >= t) for t in thresholds]
    f1 = [f1_score(y_test, proba >= t) for t in thresholds]

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, precision, label="precision")
    plt.plot(thresholds, recall, label="recall")
    plt.plot(thresholds, f1, label="F1")
    plt.axvline(0.5, color="gray", linestyle=":", label="default 0.5")
    plt.axvline(best_threshold, color="red", linestyle="--", label="chosen {:.2f}".format(best_threshold))
    plt.xlabel("threshold")
    plt.title(name + ": precision / recall / F1 vs threshold (test data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_threshold.png"))
    plt.close()

def get_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def check_fit(train_auc, test_auc):
    gap = train_auc - test_auc
    if train_auc < 0.70:
        print("Fit check: UNDERFITTING - even the train ROC-AUC is low")
    elif gap > 0.05:
        print("Fit check: OVERFITTING - train ROC-AUC is much higher than test (gap = {:.3f})".format(gap))
    else:
        print("Fit check: OK - train and test ROC-AUC are close (gap = {:.3f})".format(gap))


def evaluate_model(name, model, X_train, X_test, y_train, y_test, threshold, cv_score):
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    train = get_metrics(y_train, train_proba, threshold)
    test = get_metrics(y_test, test_proba, threshold)
    default = get_metrics(y_test, test_proba, 0.5)

    print("\n---", name, "results (threshold = {:.2f}) ---".format(threshold))
    print("              Train     Test    (Test at 0.50)")
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print("  {:<10} {:>7.3f}  {:>7.3f}    ({:.3f})".format(m, train[m], test[m], default[m]))
    check_fit(train["roc_auc"], test["roc_auc"])

    cm = confusion_matrix(y_test, (test_proba >= threshold).astype(int))
    tn, fp, fn, tp = cm.ravel()
    print("Confusion matrix (test): TN={} FP={} FN={} TP={}".format(tn, fp, fn, tp))
    print("  -> caught {} of {} cancellations, {} false alarms".format(tp, tp + fn, fp))

    results.append({
        "Model": name,
        "Threshold": threshold,
        "Train ROC-AUC": round(train["roc_auc"], 4),
        "CV ROC-AUC": round(cv_score, 4),
        "Test ROC-AUC": round(test["roc_auc"], 4),
        "Test Accuracy": round(test["accuracy"], 4),
        "Test Precision": round(test["precision"], 4),
        "Test Recall": round(test["recall"], 4),
        "Train F1": round(train["f1"], 4),
        "Test F1": round(test["f1"], 4),
    })

    plot_confusion_and_roc(name, y_test, test_proba, cm)
    plot_threshold(name, model, X_test, y_test, threshold)


def plot_confusion_and_roc(name, y_test, test_proba, cm):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Not cancelled", "Cancelled"], yticklabels=["Not cancelled", "Cancelled"])
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title(name + ": confusion matrix (test)")

    fpr, tpr, _ = roc_curve(y_test, test_proba)
    axes[1].plot(fpr, tpr, label="AUC = {:.3f}".format(roc_auc_score(y_test, test_proba)))
    axes[1].plot([0, 1], [0, 1], "k--", label="random guess")
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate (recall)")
    axes[1].set_title(name + ": ROC curve (test)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_confusion_roc.png"))
    plt.close()


def save_model(model, threshold, file):
    
    joblib.dump({"model": model, "threshold": threshold}, os.path.join(MODEL_FOLDER, file))
    print("Model saved:", os.path.join(MODEL_FOLDER, file))

MODEL_ORDER = ["Simple Logistic Regression", "Logistic Regression", "Logistic Regression (tuned)",
               "KNN", "Naive Bayes", "SVM", "Decision Tree", "Random Forest", "Extra Trees",
               "Bagging", "AdaBoost", "Gradient Boosting", "XGBoost", "LightGBM"]


def show_results():
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    new_df = pd.DataFrame(results)
    path = os.path.join(RESULT_FOLDER, "model_comparison.csv")

    # keep results of models that were not trained in this run
    if os.path.exists(path):
        old_df = pd.read_csv(path)
        old_df = old_df[~old_df["Model"].isin(new_df["Model"])]
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df

    df["order"] = df["Model"].apply(lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    df = df.sort_values("order").drop(columns="order")

    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    df.to_csv(path, index=False)
    print("\nSaved:", path)
