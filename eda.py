import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

PLOT_FOLDER = "outputs/eda_plots"
os.makedirs(PLOT_FOLDER, exist_ok=True)

sns.set_style("whitegrid")
pd.set_option("display.width", 150)

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def save_plot(file_name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, file_name))
    plt.close()
    print("Plot saved:", file_name)


def cancel_rate(df, col):
    # number of bookings and % cancelled for each value of a column
    result = df.groupby(col)["is_canceled"].agg(["count", "mean"])
    result.columns = ["bookings", "cancel_rate"]
    result["cancel_rate"] = (result["cancel_rate"] * 100).round(1)
    return result.sort_values("bookings", ascending=False)


# ------------------------------------------------------------
# 1. Load and basic info
# ------------------------------------------------------------
def basic_info(df):
    print("\n========== BASIC INFO ==========")
    print("Shape:", df.shape)
    print("\nData types:")
    print(df.dtypes)
    print("\nFirst 3 rows:")
    print(df.head(3).T)

    print("\nBookings from", df["arrival_date_year"].min(), "to", df["arrival_date_year"].max())
    print(df.groupby("arrival_date_year")["arrival_date_month"].unique())
    print("-> data starts in July 2015 and ends in August 2017")


def check_target(df):
    print("\n========== TARGET: is_canceled ==========")
    print(df["is_canceled"].value_counts())
    print("Cancel rate: {:.1f}%".format(df["is_canceled"].mean() * 100))
    print("\nBy hotel:")
    print(cancel_rate(df, "hotel"))
    print("-> 37% cancelled: the classes are not balanced, but not extremely imbalanced.")
    print("   A model that always says 'not cancelled' would already get 63% accuracy,")
    print("   so accuracy alone is not a good metric here.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["is_canceled"].value_counts().plot(kind="bar", ax=axes[0], color=["#4C72B0", "#C44E52"])
    axes[0].set_xticklabels(["Not cancelled (0)", "Cancelled (1)"], rotation=0)
    axes[0].set_title("Number of bookings")
    rate = df.groupby("hotel")["is_canceled"].mean() * 100
    rate.plot(kind="bar", ax=axes[1], color="#C44E52")
    axes[1].set_ylabel("Cancel rate (%)")
    axes[1].set_title("Cancel rate by hotel")
    axes[1].tick_params(axis="x", rotation=0)
    save_plot("01_target.png")



def check_missing_and_duplicates(df):
    print("\n========== MISSING VALUES ==========")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df) * 100).round(2)
    result = pd.DataFrame({"count": missing, "percent": missing_percent})
    print(result[result["count"] > 0])
    print("-> company 94% missing and agent 14% missing: NaN here probably means")
    print("   'booked without a company / agent', not unknown data")

    print("\n========== DUPLICATES ==========")
    dups = df.duplicated().sum()
    print("Exact duplicate rows: {} ({:.1f}%)".format(dups, dups / len(df) * 100))
    print("Cancel rate of duplicate rows: {:.1f}%".format(df[df.duplicated()]["is_canceled"].mean() * 100))
    print("-> There is no booking ID, so some duplicates can be real separate bookings")
    print("   (e.g. a group booking 10 identical rooms). We must decide how to handle them.")



def check_statistics(df):
    print("\n========== STATISTICS ==========")
    num_cols = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
                "children", "babies", "previous_cancellations", "previous_bookings_not_canceled",
                "booking_changes", "days_in_waiting_list", "adr",
                "required_car_parking_spaces", "total_of_special_requests"]
    print(df[num_cols].describe().T.round(2))

    print("\nStrange values:")
    total_guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    total_nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    print("  Bookings with 0 guests      :", (total_guests == 0).sum())
    print("  Bookings with 0 nights      :", (total_nights == 0).sum())
    print("  Negative price (adr < 0)    :", (df["adr"] < 0).sum())
    print("  Very high price (adr > 1000):", (df["adr"] > 1000).sum(), "->", df["adr"].max())
    print("  Adults > 10                 :", (df["adults"] > 10).sum())

    print("\nUnique values in text columns:")
    text_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "str"]
    for col in text_cols + ["agent", "company"]:
        print("  {:<25} {}".format(col, df[col].nunique()))



def categorical_vs_target(df):
    print("\n========== CATEGORICAL FEATURES VS CANCELLATION ==========")
    cols = ["deposit_type", "market_segment", "distribution_channel", "customer_type",
            "meal", "reserved_room_type"]
    for col in cols:
        print("\n" + col)
        print(cancel_rate(df, col))

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    axes = axes.flatten()
    for i in range(len(cols)):
        rate = cancel_rate(df, cols[i])
        rate = rate[rate["bookings"] >= 50]      # hide very small groups
        sns.barplot(x=rate["cancel_rate"], y=rate.index.astype(str), ax=axes[i])
        axes[i].axvline(df["is_canceled"].mean() * 100, color="red", linestyle="--")
        axes[i].set_title(cols[i])
        axes[i].set_xlabel("Cancel rate (%)")
    save_plot("02_categorical_vs_cancel.png")

    print("\nCountry (top 10 by bookings):")
    print(cancel_rate(df, "country").head(10))

    print("\nImportant points:")
    print(" - Non Refund deposit has 99% cancellation, which is the opposite of what we expect.")
    print("   These are mostly group bookings made by agents; worth checking more in feature engineering.")
    print(" - Groups and Online TA (travel agents) cancel much more than Direct and Corporate.")
    print(" - Portugal (PRT), the home country, has a much higher cancel rate than other countries.")



def numeric_vs_target(df):
    print("\n========== NUMERIC FEATURES VS CANCELLATION ==========")
    cols = ["lead_time", "adr", "total_of_special_requests", "required_car_parking_spaces",
            "previous_cancellations", "booking_changes", "days_in_waiting_list", "is_repeated_guest"]
    print("Mean values for not cancelled (0) vs cancelled (1):")
    print(df.groupby("is_canceled")[cols].mean().T.round(2))

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.histplot(data=df, x="lead_time", hue="is_canceled", bins=60, stat="density",
                 common_norm=False, ax=axes[0])
    axes[0].set_title("Lead time (days between booking and arrival)")

    sns.boxplot(data=df[df["adr"].between(0, 500)], x="is_canceled", y="adr", ax=axes[1])
    axes[1].set_title("Price per night (adr)")

    rate = cancel_rate(df, "total_of_special_requests").sort_index()
    sns.barplot(x=rate.index, y=rate["cancel_rate"], ax=axes[2])
    axes[2].set_title("Cancel rate by number of special requests")
    axes[2].set_ylabel("Cancel rate (%)")
    save_plot("03_numeric_vs_cancel.png")

    # lead time groups
    df = df.copy()
    df["lead_group"] = pd.cut(df["lead_time"], bins=[-1, 7, 30, 90, 180, 365, 1000],
                              labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
    print("\nCancel rate by lead time (days):")
    print(cancel_rate(df, "lead_group").sort_index())

    print("\nCancel rate by parking spaces:")
    print(cancel_rate(df, "required_car_parking_spaces").sort_index())

    print("\nImportant points:")
    print(" - Longer lead time -> more cancellations (more time to change plans).")
    print(" - Special requests -> fewer cancellations (guest is serious about the trip).")
    print(" - Parking -> 0% cancellations, which is too perfect (see leakage check).")
    print(" - Guests who cancelled before tend to cancel again.")

def time_trends(df):
    print("\n========== TIME TRENDS ==========")
    df = df.copy()
    df["month_num"] = df["arrival_date_month"].apply(lambda m: MONTHS.index(m) + 1)
    df["arrival_date"] = pd.to_datetime(dict(year=df["arrival_date_year"], month=df["month_num"],
                                             day=df["arrival_date_day_of_month"]))

    monthly = df.groupby(df["arrival_date"].dt.to_period("M"))["is_canceled"].agg(["count", "mean"])
    monthly["mean"] = (monthly["mean"] * 100).round(1)
    print("Bookings and cancel rate per arrival month:")
    print(monthly.rename(columns={"count": "bookings", "mean": "cancel_rate"}).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    monthly["count"].plot(ax=axes[0], marker="o")
    axes[0].set_title("Number of bookings by arrival month")
    monthly["mean"].plot(ax=axes[1], marker="o", color="#C44E52")
    axes[1].set_title("Cancel rate (%) by arrival month")
    save_plot("04_time_trends.png")

    print("\nCancel rate by arrival month (all years):")
    by_month = df.groupby("month_num")["is_canceled"].mean().mul(100).round(1)
    by_month.index = [MONTHS[i - 1][:3] for i in by_month.index]
    print(by_month.to_string())

    print("\nImportant points:")
    print(" - Data goes from July 2015 to August 2017, and the cancel rate changes over time.")
    print(" - In real life a model is trained on PAST bookings and used on FUTURE ones,")
    print("   so a time-based split (train on older, test on newer) is more realistic")
    print("   than a random split.")



def check_correlation(df):
    print("\n========== CORRELATION WITH is_canceled ==========")
    num_df = df.select_dtypes(include="number").drop(columns=["arrival_date_year", "agent", "company"])
    corr = num_df.corr()["is_canceled"].drop("is_canceled").sort_values()
    print(corr.round(3).to_string())
    print("-> correlation only shows straight-line relations with a 0/1 target, so small")
    print("   values don't mean useless. lead_time is the strongest numeric signal.")

    plt.figure(figsize=(12, 9))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                annot_kws={"size": 7})
    plt.title("Correlation between numeric features")
    save_plot("05_correlation.png")



def check_leakage(df):
    print("\n========== DATA LEAKAGE CHECK ==========")

    print("1. reservation_status vs is_canceled:")
    print(pd.crosstab(df["reservation_status"], df["is_canceled"]))
    print("-> 'Canceled'/'No-Show' = 1 and 'Check-Out' = 0. This IS the answer -> must drop.")
    print("   reservation_status_date is the date of the cancel or check-out -> must drop.")

    print("\n2. assigned_room_type (room given to the guest, decided at check-in):")
    df = df.copy()
    df["room_changed"] = (df["reserved_room_type"] != df["assigned_room_type"]).astype(int)
    print(cancel_rate(df, "room_changed"))
    print("-> If the room was changed, only 5% cancelled. The room is usually changed")
    print("   when the guest arrives, so this column 'knows' the guest came -> drop.")

    print("\n3. booking_changes (changes made until check-in or cancellation):")
    print(cancel_rate(df, df["booking_changes"] > 0))
    print("-> Can keep changing after the booking is made. Risky, we will test with and without it.")

    print("\n4. required_car_parking_spaces:")
    parking = df[df["required_car_parking_spaces"] > 0]
    print("  Bookings with parking:", len(parking), "| cancelled:", parking["is_canceled"].sum())
    print("-> NOT ONE booking with parking was cancelled. Real customers are not that perfect.")
    print("   Parking is most likely recorded when the guest arrives -> drop.")

    print("\n5. country:")
    print(cancel_rate(df, df["country"] == "PRT").rename(index={True: "Portugal", False: "Other"}))
    print("-> Big difference. Some studies suggest the country is often confirmed only at")
    print("   check-in, so it may also leak information. We will test with and without it.")



def print_summary():
    print("\n========== SUMMARY ==========")
    print("1. 119,390 bookings, 32 columns, 2 hotels (City Hotel and Resort Hotel).")
    print("2. 37% cancelled -> use precision, recall, F1 and ROC-AUC, not only accuracy.")
    print("3. LEAKAGE: drop reservation_status, reservation_status_date, assigned_room_type,")
    print("   required_car_parking_spaces (0 cancellations out of 7,416 -> recorded at arrival).")
    print("   Test booking_changes and country with and without.")
    print("4. company 94% missing -> keep only 'booked through a company' (yes/no).")
    print("   agent missing -> 'no agent'. children missing (4 rows) -> 0.")
    print("5. 27% exact duplicate rows -> no booking ID, so we must decide how to handle them.")
    print("6. Strange rows: 0 guests, negative or extreme adr -> remove.")
    print("7. Strong signals: deposit_type, lead_time, market_segment, special requests,")
    print("   previous cancellations, country.")
    print("8. Data from Jul 2015 to Aug 2017 -> use a time-based train/test split.")
    print("9. High-cardinality columns: country (177), agent (333), company (352) -> group rare values.")


if __name__ == "__main__":
    df = pd.read_csv("data/hotel_bookings.csv")

    basic_info(df)
    check_target(df)
    check_missing_and_duplicates(df)
    check_statistics(df)
    categorical_vs_target(df)
    numeric_vs_target(df)
    time_trends(df)
    check_correlation(df)
    check_leakage(df)
    print_summary()

    print("\nEDA done. Check the plots in", PLOT_FOLDER)
