import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from src.utils import load_data, MODEL_FOLDER, PLOT_FOLDER, RESULT_FOLDER

MODEL_FILES = {
    "Simple Logistic Regression": "simple_logistic_regression.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Logistic Regression (tuned)": "logistic_regression_tuned.pkl",
    "KNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "SVM": "svm.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Extra Trees": "extra_trees.pkl",
    "Bagging": "bagging.pkl",
    "AdaBoost": "adaboost.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "XGBoost": "xgboost.pkl",
    "LightGBM": "lightgbm.pkl",
}

GROUPS = {
    "Linear": ["Simple Logistic Regression", "Logistic Regression", "Logistic Regression (tuned)"],
    "Simple non-linear": ["KNN", "Naive Bayes", "SVM"],
    "Trees": ["Decision Tree", "Random Forest", "Extra Trees"],
    "Ensembles": ["Bagging", "AdaBoost"],
    "Boosting": ["Gradient Boosting", "XGBoost", "LightGBM"],
}

PROS_CONS = {
    "Simple Logistic Regression": ("Very easy to explain (one weight)", "Uses only lead_time, underfits"),
    "Logistic Regression": ("Easy to explain (weights, odds ratios), fast", "Only straight-line effects on log-odds"),
    "Logistic Regression (tuned)": ("L1 removed 52 useless weights", "Same limits as logistic regression"),
    "KNN": ("No training, easy idea", "Slow predictions, suffers with many one-hot columns"),
    "Naive Bayes": ("Very fast, needs little data", "Assumes independent features, weakest here"),
    "SVM": ("Strong boundary with kernels", "Training time grows with rows^2, used only 10k rows"),
    "Decision Tree": ("Easy to visualise as rules", "Unstable, overfits without limits"),
    "Random Forest": ("Strong and stable, little tuning", "Large model, less precise than boosting"),
    "Extra Trees": ("Fast, very random = low variance", "Weaker CV when training data is small"),
    "Bagging": ("Fewest false alarms", "Slow (uses many columns per tree)"),
    "AdaBoost": ("Simple boosting idea", "Chases noisy bookings, weakest tree ensemble"),
    "Gradient Boosting": ("Accurate, learns from errors", "Slow (one CPU core)"),
    "XGBoost": ("Best CV and test ROC-AUC, regularized, fast", "Many settings, needs SHAP to explain"),
    "LightGBM": ("Very fast, nearly as good as XGBoost", "Leaf-wise trees can overfit"),
}

SCENARIOS = {
    "Reminder email / ask to confirm": 0.2,  
    "Balanced (equal costs)": 1.0,
    "Overbooking the room": 2.0,              
}

SAMPLE_MODELS = ["SVM"]


def choose_best_model(df):

    print("Not ranked (CV done on a 10,000-booking sample, not comparable):", SAMPLE_MODELS)
    df = df[~df["Model"].isin(SAMPLE_MODELS)]
    df = df.sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
    best_cv = df.loc[0, "CV ROC-AUC"]
    close = df[df["CV ROC-AUC"] >= best_cv * 0.995]
    print("Models within 0.5% of the best CV ROC-AUC ({:.4f}):".format(best_cv))
    print(close[["Model", "CV ROC-AUC", "Test ROC-AUC", "Test F1"]].to_string(index=False))
    return close.sort_values("Test ROC-AUC", ascending=False).iloc[0]["Model"]


def cost_threshold(model, X_train, y_train, fp_cost):
    
    cut = int(len(X_train) * 0.8)
    temp = clone(model).fit(X_train.iloc[:cut], y_train.iloc[:cut])
    proba = temp.predict_proba(X_train.iloc[cut:])[:, 1]
    y_val = y_train.iloc[cut:].values

    best_t, best_cost = 0.5, None
    for t in np.arange(0.05, 0.96, 0.01):
        pred = proba >= t
        fn = ((pred == 0) & (y_val == 1)).sum()
        fp = ((pred == 1) & (y_val == 0)).sum()
        cost = fn * 1.0 + fp * fp_cost
        if best_cost is None or cost < best_cost:
            best_t, best_cost = t, cost
    return round(float(best_t), 2)


def business_view(model, X_train, X_test, y_train, y_test):
    print("\nThreshold chosen by business cost (on validation data, then checked on test):")
    proba = model.predict_proba(X_test)[:, 1]
    rows = []
    for scenario, fp_cost in SCENARIOS.items():
        t = cost_threshold(model, X_train, y_train, fp_cost)
        tn, fp, fn, tp = confusion_matrix(y_test, (proba >= t).astype(int)).ravel()
        rows.append({
            "Scenario": scenario, "False alarm cost": fp_cost, "Threshold": t,
            "Caught cancellations": "{} of {} ({:.0f}%)".format(tp, tp + fn, tp / (tp + fn) * 100),
            "False alarms": fp,
            "Precision": round(tp / (tp + fp), 3),
            "Test cost": round(fn * 1.0 + fp * fp_cost),
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print("-> cheap false alarms (reminders): low threshold, catch almost every cancellation")
    print("-> expensive false alarms (overbooking): high threshold, act only when the model is sure")
    table.to_csv(os.path.join(RESULT_FOLDER, "business_thresholds.csv"), index=False)
    return table


def plot_roc_best_per_group(df, X_test, y_test):
    plt.figure(figsize=(7, 6))
    for group, models in GROUPS.items():
        part = df[df["Model"].isin(models) & ~df["Model"].isin(SAMPLE_MODELS)]
        part = part.sort_values("CV ROC-AUC", ascending=False)
        if len(part) == 0:
            continue
        name = part.iloc[0]["Model"]
        model = joblib.load(os.path.join(MODEL_FOLDER, MODEL_FILES[name]))["model"]
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label="{} - {} (AUC {:.3f})".format(group, name, roc_auc_score(y_test, proba)))
    plt.plot([0, 1], [0, 1], "k--", label="random guess")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate (recall)")
    plt.title("Best model of each group (test data)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "roc_best_per_group.png"))
    plt.close()


def run_final_comparison():
    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)
    df = pd.read_csv(os.path.join(RESULT_FOLDER, "model_comparison.csv"))
    pd.set_option("display.width", 200)
    print(df.sort_values("CV ROC-AUC", ascending=False)[
        ["Model", "CV ROC-AUC", "Test ROC-AUC", "Test Precision", "Test Recall", "Test F1"]].to_string(index=False))

    print("\nBest model of each group (by CV ROC-AUC):")
    rows = []
    for group, models in GROUPS.items():
        part = df[df["Model"].isin(models) & ~df["Model"].isin(SAMPLE_MODELS)]
        part = part.sort_values("CV ROC-AUC", ascending=False)
        if len(part) > 0:
            best = part.iloc[0]
            rows.append({"Group": group, "Model": best["Model"], "CV ROC-AUC": best["CV ROC-AUC"],
                         "Test ROC-AUC": best["Test ROC-AUC"], "Test F1": best["Test F1"]})
    print(pd.DataFrame(rows).to_string(index=False))

    print()
    best_name = choose_best_model(df)
    print("\nBEST MODEL:", best_name)

    X_train, X_test, y_train, y_test = load_data()
    saved = joblib.load(os.path.join(MODEL_FOLDER, MODEL_FILES[best_name]))
    best_model = saved["model"]
    baseline = joblib.load(os.path.join(MODEL_FOLDER, MODEL_FILES["Logistic Regression"]))

    print("\nCompared with the Logistic Regression baseline (F1 thresholds, test data):")
    for name, m, t in [("Logistic Regression", baseline["model"], baseline["threshold"]),
                       (best_name, best_model, saved["threshold"])]:
        tn, fp, fn, tp = confusion_matrix(y_test, (m.predict_proba(X_test)[:, 1] >= t).astype(int)).ravel()
        print("  {:<20} caught {} of {} cancellations, {} false alarms".format(name, tp, tp + fn, fp))

    if best_name in GROUPS["Boosting"]:
        print("\nWhy", best_name, "is the best here:")
        print(" - it learns combinations (e.g. country x agent x lead time) that logistic regression can't")
        print(" - each tree corrects the errors of the previous ones, instead of averaging independent trees")
        print(" - regularization (shallow trees, reg_lambda, subsample) keeps it stable on future bookings")
    top5 = df[~df["Model"].isin(SAMPLE_MODELS)].sort_values("Test ROC-AUC", ascending=False).head(5)
    print(" - the top 5 models are within {:.3f} test ROC-AUC of each other: the data itself is the limit now".format(
        top5["Test ROC-AUC"].max() - top5["Test ROC-AUC"].min()))

    business_view(best_model, X_train, X_test, y_train, y_test)

    print("\nAdvantages and disadvantages:")
    pc = pd.DataFrame([{"Model": m, "Advantage": PROS_CONS[m][0], "Disadvantage": PROS_CONS[m][1]}
                       for m in df["Model"] if m in PROS_CONS])
    pd.set_option("display.max_colwidth", 70)
    print(pc.to_string(index=False))
    pc.to_csv(os.path.join(RESULT_FOLDER, "pros_and_cons.csv"), index=False)

    with open(os.path.join(RESULT_FOLDER, "best_model.txt"), "w") as f:
        f.write(best_name + "\n" + MODEL_FILES[best_name] + "\n")
    print("\nSaved best model name in", os.path.join(RESULT_FOLDER, "best_model.txt"))

    plot_roc_best_per_group(df, X_test, y_test)
    return best_name
