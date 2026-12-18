# explain.py
# Functions to explain how the models make predictions.
# Logistic Regression -> weights (coefficients), bias (intercept), odds ratios

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils import PLOT_FOLDER, get_feature_names, file_name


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
