# explain.py
# Functions to explain how the models make predictions.
# Logistic Regression -> weights (coefficients), bias (intercept), odds ratios

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

from src.utils import PLOT_FOLDER, RANDOM_STATE, get_feature_names, file_name


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def show_logistic_weights(model, top_n=15):
    # prints weights, bias and odds ratios of a logistic regression model
    logreg = model.named_steps["model"]
    names = get_feature_names(model)

    coef = pd.DataFrame({"feature": names, "weight": logreg.coef_[0]})
    coef["odds_ratio"] = np.exp(coef["weight"])
    coef["abs_weight"] = coef["weight"].abs()
    coef = coef.sort_values("abs_weight", ascending=False)

    b = logreg.intercept_[0]
    print("\nBias (intercept) b = {:.4f}".format(b))
    print("  -> for a booking where every scaled feature = 0 (an 'average' booking with all")
    print("     baseline categories), probability = sigmoid({:.3f}) = {:.3f}".format(b, sigmoid(b)))
    print("Number of weights:", len(coef), "| weights exactly 0:", (coef["weight"] == 0).sum())

    print("\nTop", top_n, "weights:")
    print("  odds ratio = e^weight -> how many times the odds of cancelling are multiplied")
    show = coef.head(top_n)[["feature", "weight", "odds_ratio"]].copy()
    show["feature"] = show["feature"].str.replace("num__", "").str.replace("cat__", "")
    print(show.round(3).to_string(index=False))

    equation = "z = "
    for i, row in coef.head(4).iterrows():
        equation += "({:.3f} x {}) + ".format(row["weight"], row["feature"].replace("num__", "").replace("cat__", ""))
    equation += "... + ({:.3f})".format(b)
    print("\nEquation (top 4 terms):")
    print("  " + equation)
    print("  probability of cancel = 1 / (1 + e^-z)")
    return coef


def plot_logistic_weights(name, coef, top_n=20):
    top = coef.head(top_n).sort_values("weight")
    labels = top["feature"].str.replace("num__", "").str.replace("cat__", "")
    colors = ["#C44E52" if w > 0 else "#4C72B0" for w in top["weight"]]
    plt.figure(figsize=(9, 7))
    plt.barh(labels, top["weight"], color=colors)
    plt.axvline(0, color="black")
    plt.title(name + ": top {} weights (red = more cancel, blue = less)".format(top_n))
    plt.xlabel("weight (change in log-odds)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_weights.png"))
    plt.close()


def explain_one_booking(model, X_test, y_test, index=0):
    # shows step by step how logistic regression calculates the probability for one booking
    logreg = model.named_steps["model"]
    names = [n.replace("num__", "").replace("cat__", "") for n in get_feature_names(model)]
    row = X_test.iloc[[index]]
    x = model.named_steps["preprocessor"].transform(row)[0]

    contributions = pd.DataFrame({"feature": names, "x": x, "w": logreg.coef_[0]})
    contributions["w_times_x"] = contributions["w"] * contributions["x"]
    contributions = contributions[contributions["w_times_x"] != 0]
    contributions = contributions.reindex(contributions["w_times_x"].abs().sort_values(ascending=False).index)

    b = logreg.intercept_[0]
    z = contributions["w_times_x"].sum() + b
    print("\nExample booking (actual: {}):".format("cancelled" if y_test.iloc[index] == 1 else "not cancelled"))
    print(row[["hotel", "lead_time", "deposit_type", "market_segment", "country",
               "total_of_special_requests", "previous_cancellations"]].to_string(index=False))
    print("\nBiggest w*x terms:")
    print(contributions.head(6)[["feature", "x", "w", "w_times_x"]].round(3).to_string(index=False))
    print("  ... ({} more terms)".format(len(contributions) - 6))
    print("z = sum(w*x) + b = {:.3f} + ({:.3f}) = {:.3f}".format(z - b, b, z))
    print("probability = 1 / (1 + e^-({:.3f})) = {:.3f}".format(z, sigmoid(z)))
    print("model.predict_proba(): {:.3f} (same)".format(model.predict_proba(row)[0, 1]))


# Permutation importance:
# shuffle one ORIGINAL column of the test data (e.g. "country") and check how much
# ROC-AUC drops. Works for any model (KNN, SVM, Naive Bayes have no weights to show).
# sample_size -> slow models (KNN, SVM) use a sample of the test data to save time
def show_permutation_importance(name, model, X_test, y_test, sample_size=None):
    X = X_test
    y = y_test
    if sample_size is not None and sample_size < len(X_test):
        X = X_test.sample(sample_size, random_state=RANDOM_STATE)
        y = y_test.loc[X.index]

    result = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=3,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    perm = pd.DataFrame({"feature": X.columns, "auc_drop": result.importances_mean,
                         "std": result.importances_std}).sort_values("auc_drop", ascending=False)

    print("\nPermutation importance (drop in test ROC-AUC when the column is shuffled, {} rows):".format(len(X)))
    print(perm.head(10).round(4).to_string(index=False))

    top = perm.head(15)
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["auc_drop"], xerr=top["std"])
    plt.gca().invert_yaxis()
    plt.title(name + ": permutation importance (test data)")
    plt.xlabel("drop in ROC-AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_permutation_importance.png"))
    plt.close()
    return perm


# Built-in feature importance of tree models:
# every split reduces the Gini impurity a bit. Importance of a feature =
# total impurity reduction from splits on that feature / total of all features.
# One-hot columns are added back together (e.g. all country_XXX -> "country").
# It is calculated on TRAINING data and shows no direction (+/-).
def group_name(feature):
    from feature_engineering import CATEGORY_COLS
    name = feature.replace("num__", "").replace("cat__", "")
    for col in CATEGORY_COLS:
        if name.startswith(col + "_"):
            return col
    return name


def show_feature_importance(name, model, importances=None):
    if importances is None:
        importances = model.named_steps["model"].feature_importances_
    names = get_feature_names(model)
    imp = pd.DataFrame({"feature": names, "importance": importances})
    imp["group"] = imp["feature"].apply(group_name)
    grouped = imp.groupby("group")["importance"].sum().sort_values(ascending=False)

    print("\nBuilt-in feature importance (adds up to 1, from training data):")
    for feature, value in grouped.head(12).items():
        print("  {:<28} {:.3f}  {}".format(feature, value, "#" * int(value * 60)))

    top = grouped.head(15)
    plt.figure(figsize=(8, 6))
    plt.barh(top.index, top.values)
    plt.gca().invert_yaxis()
    plt.title(name + ": feature importance")
    plt.xlabel("importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_feature_importance.png"))
    plt.close()
    return grouped


# SHAP values (for boosting models)
# Splits every single prediction into the contribution of each feature:
#   log-odds = base value + shap(feature 1) + shap(feature 2) + ... + shap(feature n)
#   probability = sigmoid(log-odds)
# base value = average log-odds of the model
# shap > 0 -> pushes towards "cancel", shap < 0 -> pushes towards "not cancel"
# Logistic regression has ONE weight per feature for every booking,
# with SHAP the contribution is DIFFERENT for every booking.
def show_shap(name, model, X_test, sample_size=1000):
    import shap
    from feature_engineering import NUMERIC_COLS

    sample = X_test.sample(min(sample_size, len(X_test)), random_state=RANDOM_STATE)
    booster = model.named_steps["model"]
    sample_ready = model.named_steps["preprocessor"].transform(sample)
    names = list(get_feature_names(model))

    explainer = shap.TreeExplainer(booster)
    values = explainer.shap_values(sample_ready)
    if isinstance(values, list):          # some versions return one array per class
        values = values[1]
    values = np.array(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    base = float(np.ravel(explainer.expected_value)[-1])

    # add up one-hot columns -> one value for "country", "agent", ...
    shap_df = pd.DataFrame(values, columns=[group_name(n) for n in names])
    shap_df = shap_df.T.groupby(level=0).sum().T

    importance = shap_df.abs().mean().sort_values(ascending=False)
    print("\nSHAP importance (average |effect| on log-odds, {} test bookings):".format(len(sample)))
    for feature, value in importance.head(12).items():
        print("  {:<28} {:.4f}".format(feature, value))

    print("\nDirection for number features (correlation of value with its SHAP value):")
    for col in NUMERIC_COLS:
        # skip features where almost every booking has the same value (e.g. only a few
        # bookings were ever on a waiting list) -> the correlation would mean nothing
        not_default = (sample[col] != sample[col].mode()[0]).sum()
        if not_default < 20:
            print("  {:<30} (only {} bookings differ from the usual value, not enough to judge)".format(col, not_default))
            continue
        if col in shap_df.columns:
            corr = np.corrcoef(sample[col].fillna(sample[col].median()), shap_df[col])[0, 1]
            if abs(corr) > 0.3:
                print("  {:<30} {:+.2f}  ({})".format(col, corr,
                      "higher -> more likely to cancel" if corr > 0 else "higher -> less likely to cancel"))

    # explain one booking
    contrib = shap_df.iloc[0].sort_values(key=abs, ascending=False)
    total = base + contrib.sum()
    print("\nExplaining one booking:")
    print(sample.iloc[[0]][["hotel", "lead_time", "deposit_type", "market_segment", "country",
                            "agent", "total_of_special_requests"]].to_string(index=False))
    print("  base value (average log-odds) = {:+.3f} -> probability {:.3f}".format(base, 1 / (1 + np.exp(-base))))
    for feature, value in contrib.head(6).items():
        print("   {:<28} {:+.3f}".format(feature, value))
    print("   ... {} more features       {:+.3f}".format(len(contrib) - 6, contrib.iloc[6:].sum()))
    print("  log-odds = {:.3f} -> probability = 1 / (1 + e^-({:.3f})) = {:.3f}".format(
        total, total, 1 / (1 + np.exp(-total))))
    print("  model.predict_proba(): {:.3f} (same)".format(model.predict_proba(sample.iloc[[0]])[0, 1]))

    plt.figure(figsize=(8, 6))
    top = importance.head(15)
    plt.barh(top.index, top.values)
    plt.gca().invert_yaxis()
    plt.title(name + ": SHAP importance")
    plt.xlabel("mean |SHAP value| (log-odds)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_shap_importance.png"))
    plt.close()

    # beeswarm for number features: each dot = one booking, colour = feature value
    num_idx = [i for i, n in enumerate(names) if n.startswith("num__")]
    shap.summary_plot(values[:, num_idx], np.array(sample_ready)[:, num_idx],
                      feature_names=[names[i].replace("num__", "") for i in num_idx], show=False)
    plt.title(name + ": SHAP values (number features)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name(name) + "_shap_beeswarm.png"))
    plt.close()
