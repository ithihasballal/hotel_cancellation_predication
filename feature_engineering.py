import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

import warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 20)

TARGET = "is_canceled"
SPLIT_DATE = "2017-04-01"          # train: arrivals before this date, test: from this date
OUTPUT_FOLDER = "data/processed"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


LEAKAGE_COLS = [
    "reservation_status",          
    "reservation_status_date",      
    "assigned_room_type",           
    "required_car_parking_spaces",  
    "booking_changes",              
]


NUMERIC_COLS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "total_nights",
                "adults", "kids", "adr", "adr_per_person", "previous_cancellations",
                "previous_bookings_not_canceled", "is_repeated_guest", "days_in_waiting_list",
                "total_of_special_requests", "booked_via_agent", "booked_via_company"]
CATEGORY_COLS = ["hotel", "meal", "market_segment", "distribution_channel", "deposit_type",
                 "customer_type", "reserved_room_type", "country", "agent",
                 "arrival_month", "arrival_weekday"]

def remove_wrong_rows(df):
    print("Rows before:", len(df))

    total_guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[total_guests > 0]                       
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]  
    df = df[df["market_segment"] != "Undefined"]     
    df = df[df["distribution_channel"] != "Undefined"]
    print("Rows after removing wrong rows:", len(df))

    before = len(df)
    df = df.drop_duplicates()
    print("Duplicates removed:", before - len(df))
    print("Rows after removing duplicates:", len(df))
    return df

def clean_data(df):
    df = df.copy()

    df["children"] = df["children"].fillna(0)
    df["meal"] = df["meal"].replace("Undefined", "SC")    

    df["booked_via_agent"] = np.where(df["agent"].isnull(), 0, 1)
    df["booked_via_company"] = np.where(df["company"].isnull(), 0, 1)
    df["agent"] = df["agent"].apply(lambda a: "none" if pd.isnull(a) else "agent_" + str(int(a)))

    df["kids"] = df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    guests = (df["adults"] + df["kids"]).replace(0, 1)
    df["adr_per_person"] = df["adr"] / guests

    month_num = df["arrival_date_month"].apply(lambda m: MONTHS.index(m) + 1)
    df["arrival_date"] = pd.to_datetime(dict(year=df["arrival_date_year"], month=month_num,
                                             day=df["arrival_date_day_of_month"]))
    df["arrival_month"] = df["arrival_date_month"].str[:3]
    df["arrival_weekday"] = df["arrival_date"].dt.day_name().str[:3]

    drop_cols = LEAKAGE_COLS + ["company", "children", "babies", "arrival_date_year",
                                "arrival_date_week_number", "arrival_date_day_of_month",
                                "arrival_date_month"]
    df = df.drop(columns=drop_cols, errors="ignore")
    return df


def quick_auc(train, test, num_cols, cat_cols):
    X = pd.get_dummies(pd.concat([train, test])[num_cols + cat_cols], columns=cat_cols).fillna(0)
    X_tr = X.iloc[:len(train)]
    X_te = X.iloc[len(train):]
    tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
    tree.fit(X_tr, train[TARGET])
    return roc_auc_score(test[TARGET], tree.predict_proba(X_te)[:, 1])


def leakage_test(raw):
    print("\nROC-AUC of a quick decision tree (train: before", SPLIT_DATE, "| test: after)")
    data = raw.copy()
    month_num = data["arrival_date_month"].apply(lambda m: MONTHS.index(m) + 1)
    data["arrival_date"] = pd.to_datetime(dict(year=data["arrival_date_year"], month=month_num,
                                               day=data["arrival_date_day_of_month"]))
    data["room_changed"] = (data["reserved_room_type"] != data["assigned_room_type"]).astype(int)
    top = data["country"].value_counts().head(15).index
    data["country_top"] = data["country"].where(data["country"].isin(top), "other")

    train = data[data["arrival_date"] < SPLIT_DATE]
    test = data[data["arrival_date"] >= SPLIT_DATE]

    base_num = ["lead_time", "adr", "total_of_special_requests", "previous_cancellations",
                "is_repeated_guest", "stays_in_week_nights", "stays_in_weekend_nights", "adults"]
    base_cat = ["deposit_type", "market_segment", "customer_type", "hotel"]

    base = quick_auc(train, test, base_num, base_cat)
    print("  {:<35} {:.4f}".format("base features", base))
    for col in ["required_car_parking_spaces", "room_changed", "booking_changes"]:
        score = quick_auc(train, test, base_num + [col], base_cat)
        print("  {:<35} {:.4f}  ({:+.4f})".format("+ " + col, score, score - base))
    score = quick_auc(train, test, base_num, base_cat + ["country_top"])
    print("  {:<35} {:.4f}  ({:+.4f})".format("+ country", score, score - base))

    print("\nDecision:")
    print("  parking          -> DROP: 0 cancellations in 7,416 bookings is not real behaviour")
    print("  room_changed     -> DROP: assigned room is decided at check-in")
    print("  booking_changes  -> DROP: changes happen after booking, and it adds very little")
    print("  country          -> KEEP: nationality is usually entered when booking, and the")
    print("                      pattern makes sense (local guests book and cancel more easily)")

def time_split(df):
    df = df.sort_values("arrival_date", kind="stable")
    train = df[df["arrival_date"] < SPLIT_DATE]
    test = df[df["arrival_date"] >= SPLIT_DATE]
    print("Train: {} -> {} | {} rows | cancel rate {:.1f}%".format(
        train["arrival_date"].min().date(), train["arrival_date"].max().date(),
        len(train), train[TARGET].mean() * 100))
    print("Test : {} -> {} | {} rows | cancel rate {:.1f}%".format(
        test["arrival_date"].min().date(), test["arrival_date"].max().date(),
        len(test), test[TARGET].mean() * 100))
    print("Test size: {:.1f}% of the data".format(len(test) / len(df) * 100))

    X_train = train[NUMERIC_COLS + CATEGORY_COLS]
    X_test = test[NUMERIC_COLS + CATEGORY_COLS]
    return X_train, X_test, train[TARGET], test[TARGET]

def build_preprocessor():
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist",
                                  drop="first", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_steps, NUMERIC_COLS),
        ("cat", category_steps, CATEGORY_COLS),
    ])
    return preprocessor


def main():
    print("========== STEP 1: LOAD DATA ==========")
    raw = pd.read_csv("data/hotel_bookings.csv")
    print("Shape:", raw.shape)

    print("\n========== STEP 2: REMOVE WRONG ROWS AND DUPLICATES ==========")
    df = remove_wrong_rows(raw)
    print("Cancel rate after cleaning: {:.1f}%".format(df[TARGET].mean() * 100))

    print("\n========== STEP 3: CLEAN COLUMNS AND NEW FEATURES ==========")
    df = clean_data(df)
    print("Columns now:", df.shape[1])
    print(df[["lead_time", "total_nights", "kids", "adr_per_person", "booked_via_agent",
              "agent", "arrival_month", "arrival_weekday"]].head())
    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    print("\n========== STEP 4: LEAKAGE TEST ==========")
    leakage_test(raw.drop_duplicates())

    print("\n========== STEP 5: TIME-BASED SPLIT ==========")
    X_train, X_test, y_train, y_test = time_split(df)
    print("-> cancel rate is higher in the test period. This is 'data drift',")
    print("   the model has to work on a future that is a bit different from the past.")

    print("\n========== STEP 6: PREPROCESSOR ==========")
    preprocessor = build_preprocessor()
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)
    print("Features after encoding:", X_train_ready.shape[1])
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    for col, cats, rare in zip(CATEGORY_COLS, encoder.categories_, encoder.infrequent_categories_):
        n_rare = 0 if rare is None else len(rare)
        print("  {:<22} {:>4} values -> {:>3} kept, {:>3} grouped as infrequent".format(
            col, len(cats), len(cats) - n_rare, n_rare))
    print("Check: train scaled mean {:.3f} | test scaled mean {:.3f}".format(
        X_train_ready[:, :len(NUMERIC_COLS)].mean(), X_test_ready[:, :len(NUMERIC_COLS)].mean()))

    print("\n========== STEP 7: SAVE FILES ==========")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    X_train.to_csv(OUTPUT_FOLDER + "/X_train.csv", index=False)
    X_test.to_csv(OUTPUT_FOLDER + "/X_test.csv", index=False)
    y_train.to_csv(OUTPUT_FOLDER + "/y_train.csv", index=False)
    y_test.to_csv(OUTPUT_FOLDER + "/y_test.csv", index=False)
    print("Saved X_train, X_test, y_train, y_test in", OUTPUT_FOLDER)
    print("\nFeature engineering done.")


if __name__ == "__main__":
    main()
