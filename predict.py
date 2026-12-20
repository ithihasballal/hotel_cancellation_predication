import os
import joblib
import numpy as np
import pandas as pd
import shap

from feature_engineering import clean_data, NUMERIC_COLS, CATEGORY_COLS
from src.explain import group_name

import warnings
warnings.filterwarnings("ignore")


def load_best_model():
    with open("outputs/results/best_model.txt") as f:
        name, file = f.read().splitlines()[:2]
    saved = joblib.load(os.path.join("models", file))
    print("Using best model:", name, "| threshold:", saved["threshold"])
    return name, saved["model"], saved["threshold"]


def load_business_thresholds():
    path = "outputs/results/business_thresholds.csv"
    if os.path.exists(path):
        return pd.read_csv(path)[["Scenario", "Threshold"]]
    return None


def top_reasons(model, X_one, n=4):
    booster = model.named_steps["model"]
    X_ready = model.named_steps["preprocessor"].transform(X_one)
    names = model.named_steps["preprocessor"].get_feature_names_out()
    try:
        values = np.array(shap.TreeExplainer(booster).shap_values(X_ready))
    except Exception:
        return []
    if values.ndim == 3:
        values = values[:, :, 1]
    contrib = pd.Series(values[0], index=[group_name(n) for n in names]).groupby(level=0).sum()
    contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    return [("{} = {}".format(f, X_one.iloc[0][f]) if f in X_one.columns else f, v)
            for f, v in contrib.head(n).items()]


if __name__ == "__main__":
    name, model, threshold = load_best_model()
    business = load_business_thresholds()

    base = {"arrival_date_year": 2017, "arrival_date_month": "September", "arrival_date_day_of_month": 15,
            "children": 0, "babies": 0, "meal": "BB", "company": np.nan, "is_repeated_guest": 0,
            "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
            "reserved_room_type": "A", "days_in_waiting_list": 0}
    new_bookings = pd.DataFrame([
        {**base, "hotel": "City Hotel", "lead_time": 300, "stays_in_weekend_nights": 1,
         "stays_in_week_nights": 2, "adults": 2, "country": "PRT", "market_segment": "Online TA",
         "distribution_channel": "TA/TO", "deposit_type": "No Deposit", "agent": 9,
         "customer_type": "Transient", "adr": 110, "total_of_special_requests": 0},
        {**base, "hotel": "Resort Hotel", "lead_time": 5, "stays_in_weekend_nights": 2,
         "stays_in_week_nights": 5, "adults": 2, "children": 2, "country": "GBR", "market_segment": "Direct",
         "distribution_channel": "Direct", "deposit_type": "No Deposit", "agent": np.nan,
         "customer_type": "Transient", "adr": 150, "total_of_special_requests": 2, "is_repeated_guest": 1,
         "previous_bookings_not_canceled": 3},
        {**base, "hotel": "City Hotel", "lead_time": 60, "stays_in_weekend_nights": 0,
         "stays_in_week_nights": 3, "adults": 1, "country": "DEU", "market_segment": "Corporate",
         "distribution_channel": "Corporate", "deposit_type": "No Deposit", "agent": np.nan,
         "company": 40, "customer_type": "Transient", "adr": 90, "total_of_special_requests": 1},
        {**base, "hotel": "City Hotel", "lead_time": 120, "stays_in_weekend_nights": 1,
         "stays_in_week_nights": 1, "adults": 2, "country": "XYZ", "market_segment": "Online TA",
         "distribution_channel": "TA/TO", "deposit_type": "No Deposit", "agent": 999,
         "customer_type": "Transient", "adr": 100, "total_of_special_requests": 0},
    ])

    X_new = clean_data(new_bookings)[NUMERIC_COLS + CATEGORY_COLS]
    proba = model.predict_proba(X_new)[:, 1]

    print("\n========== NEW BOOKINGS ==========")
    for i in range(len(new_bookings)):
        b = new_bookings.iloc[i]
        print("\nBooking {}: {} | lead time {} days | {} | country {} | special requests {}".format(
            i + 1, b["hotel"], b["lead_time"], b["market_segment"], b["country"], b["total_of_special_requests"]))
        print("  Probability of cancellation: {:.1%}".format(proba[i]))
        print("  Prediction (threshold {:.2f}): {}".format(
            threshold, "LIKELY TO CANCEL" if proba[i] >= threshold else "likely to arrive"))
        if business is not None:
            for _, row in business.iterrows():
                action = "act" if proba[i] >= row["Threshold"] else "no action"
                print("    {:<34} (threshold {:.2f}) -> {}".format(row["Scenario"], row["Threshold"], action))
        reasons = top_reasons(model, X_new.iloc[[i]])
        if reasons:
            print("  Main reasons (SHAP, + = towards cancel):")
            for feature, value in reasons:
                print("    {:<40} {:+.2f}".format(feature, value))

    print("\nNote: booking 4 has a country and an agent the model has never seen;")
    print("      they are handled as 'infrequent' instead of giving an error.")
