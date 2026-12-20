import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from feature_engineering import build_preprocessor, NUMERIC_COLS
from src.utils import (make_model, tune_model, find_best_threshold, evaluate_model, save_model,
                       get_feature_names, RANDOM_STATE)
from src.explain import show_permutation_importance

SVM_SAMPLE = 10000   

def train_knn(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 4: K-NEAREST NEIGHBOURS (KNN)")
    print("=" * 60)

    model = make_model(build_preprocessor(), KNeighborsClassifier(n_jobs=-1))
    param_grid = {
        "model__n_neighbors": [25, 51, 101],
        "model__weights": ["uniform", "distance"], 
    }
    grid = tune_model("KNN", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_
    explain_knn(best_model, X_train, X_test, y_train, y_test)

    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("KNN", best_model, X_train, X_test, y_train, y_test, threshold, grid.best_score_)
    show_permutation_importance("KNN", best_model, X_test, y_test, sample_size=3000)
    save_model(best_model, threshold, "knn.pkl")
    return best_model


def explain_knn(model, X_train, X_test, y_train, y_test, index=0):
    knn = model.named_steps["model"]
    booking = model.named_steps["preprocessor"].transform(X_test.iloc[[index]])
    distances, neighbour_index = knn.kneighbors(booking)
    neighbour_labels = y_train.iloc[neighbour_index[0]].values

    print("\nExample booking (actual: {}):".format("cancelled" if y_test.iloc[index] == 1 else "not cancelled"))
    print(X_test.iloc[[index]][["hotel", "lead_time", "deposit_type", "market_segment", "country"]].to_string(index=False))
    print("Its {} nearest bookings in the training data:".format(knn.n_neighbors))
    print("  closest distance {:.2f} | farthest distance {:.2f}".format(distances[0].min(), distances[0].max()))
    print("  cancelled neighbours: {} of {}".format(neighbour_labels.sum(), knn.n_neighbors))
    print("  -> simple vote: {:.3f}".format(neighbour_labels.mean()))
    print("  model.predict_proba(): {:.3f} (weights = '{}')".format(
        model.predict_proba(X_test.iloc[[index]])[0, 1], knn.weights))
    print("Closest 3 neighbours:")
    print(X_train.iloc[neighbour_index[0][:3]][["hotel", "lead_time", "deposit_type",
                                                 "market_segment", "country"]].to_string(index=False))


def train_naive_bayes(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 5: NAIVE BAYES (Gaussian)")
    print("=" * 60)

    model = make_model(build_preprocessor(), GaussianNB())
    param_grid = {"model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 0.3]}
    grid = tune_model("Naive Bayes", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_
    explain_naive_bayes(best_model)

    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Naive Bayes", best_model, X_train, X_test, y_train, y_test, threshold, grid.best_score_)
    show_permutation_importance("Naive Bayes", best_model, X_test, y_test)
    save_model(best_model, threshold, "naive_bayes.pkl")
    return best_model


def explain_naive_bayes(model):
    nb = model.named_steps["model"]
    names = [n.replace("num__", "") for n in get_feature_names(model)]
    print("\nPrior probabilities (from the training data):")
    print("  P(not cancelled) = {:.3f} | P(cancelled) = {:.3f}".format(nb.class_prior_[0], nb.class_prior_[1]))
    means = pd.DataFrame({"feature": names, "mean_not_cancelled": nb.theta_[0],
                          "mean_cancelled": nb.theta_[1]})
    means = means[means["feature"].isin(NUMERIC_COLS)]
    means["difference"] = means["mean_cancelled"] - means["mean_not_cancelled"]
    means = means.reindex(means["difference"].abs().sort_values(ascending=False).index)
    print("\nLearned means of the (scaled) number features in each class:")
    print(means.head(8).round(3).to_string(index=False))
    print("-> e.g. cancelled bookings have a much higher lead_time on average.")
    print("   For a new booking, each feature 'votes' separately using these normal curves.")

def train_svm(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 6: SUPPORT VECTOR MACHINE (RBF kernel)")
    print("=" * 60)

    X_small = X_train.iloc[-SVM_SAMPLE:]
    y_small = y_train.iloc[-SVM_SAMPLE:]
    print("Training on the newest {} bookings (out of {})".format(len(X_small), len(X_train)))

    model = make_model(build_preprocessor(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
    param_grid = {
        "model__C": [0.3, 1, 3],        
        "model__gamma": ["scale", 0.003],  
    }
    grid = tune_model("SVM", model, param_grid, X_small, y_small)
    best_model = grid.best_estimator_

    svm = best_model.named_steps["model"]
    print("\nSupport vectors: {} of {} training bookings ({:.0f}%)".format(
        svm.n_support_.sum(), len(X_small), svm.n_support_.sum() / len(X_small) * 100))
    print("  not cancelled: {} | cancelled: {}".format(svm.n_support_[0], svm.n_support_[1]))
    print("  -> only these bookings define the boundary, the others don't matter")
    distance = best_model.decision_function(X_test.iloc[[0]])[0]
    print("Example booking: distance from boundary = {:.3f} ({} side) -> probability {:.3f}".format(
        distance, "cancel" if distance > 0 else "not cancel", best_model.predict_proba(X_test.iloc[[0]])[0, 1]))

    threshold = find_best_threshold(best_model, X_small, y_small)
    evaluate_model("SVM", best_model, X_small, X_test, y_small, y_test, threshold, grid.best_score_)
    show_permutation_importance("SVM", best_model, X_test, y_test, sample_size=3000)
    save_model(best_model, threshold, "svm.pkl")
    return best_model
