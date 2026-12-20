import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from feature_engineering import build_preprocessor
from src.utils import (make_model, tune_model_random, find_best_threshold, evaluate_model,
                       save_model, PLOT_FOLDER, RANDOM_STATE)
from src.explain import show_feature_importance, show_shap


def train_gradient_boosting(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 12: GRADIENT BOOSTING")
    print("=" * 60)

    model = make_model(build_preprocessor(), GradientBoostingClassifier(random_state=RANDOM_STATE))

    param_grid = {
        "model__n_estimators": [150, 200],
        "model__max_depth": [3, 4],
        "model__learning_rate": [0.1],
        "model__subsample": [0.8, 1.0],    
    }
    search = tune_model_random("Gradient Boosting", model, param_grid, X_train, y_train, n_iter=4)
    best_model = search.best_estimator_

    gb = best_model.named_steps["model"]
    X_test_ready = best_model.named_steps["preprocessor"].transform(X_test)
    aucs = [roc_auc_score(y_test, p[:, 1]) for p in gb.staged_predict_proba(X_test_ready)]
    n = len(aucs)
    for k in [1, 10, 50, 100, n]:
        print("  after {:>3} trees -> test ROC-AUC {:.4f}".format(k, aucs[k - 1]))
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, n + 1), aucs)
    plt.xlabel("number of trees")
    plt.ylabel("test ROC-AUC")
    plt.title("Gradient Boosting: ROC-AUC vs number of trees")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "gradient_boosting_auc_vs_trees.png"))
    plt.close()

    show_feature_importance("Gradient Boosting", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Gradient Boosting", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_shap("Gradient Boosting", best_model, X_test)
    save_model(best_model, threshold, "gradient_boosting.pkl")
    return best_model

def train_xgboost(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 13: XGBOOST")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, tree_method="hist",
                                     eval_metric="logloss"))
    param_grid = {
        "model__n_estimators": [300, 600],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [4, 6, 8],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.5, 0.8],
        "model__min_child_weight": [1, 5],
        "model__reg_lambda": [1, 5],
        "model__gamma": [0, 0.1],
    }
    search = tune_model_random("XGBoost", model, param_grid, X_train, y_train, n_iter=10)
    best_model = search.best_estimator_

    show_feature_importance("XGBoost", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("XGBoost", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_shap("XGBoost", best_model, X_test)
    save_model(best_model, threshold, "xgboost.pkl")
    return best_model


def train_lightgbm(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 14: LIGHTGBM")
    print("=" * 60)

    model = make_model(build_preprocessor(),
                       LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbose=-1))
    param_grid = {
        "model__n_estimators": [300, 600],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__num_leaves": [15, 31, 63],
        "model__min_child_samples": [20, 50, 100],
        "model__subsample": [0.8, 1.0],
        "model__subsample_freq": [1],
        "model__colsample_bytree": [0.5, 0.8],
        "model__reg_lambda": [0, 1, 5],
    }
    search = tune_model_random("LightGBM", model, param_grid, X_train, y_train, n_iter=10)
    best_model = search.best_estimator_

    show_feature_importance("LightGBM", best_model)
    print("(LightGBM's built-in importance counts SPLITS, not error reduction,")
    print(" so features with many values like lead_time and adr look bigger. SHAP is fairer.)")
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("LightGBM", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_shap("LightGBM", best_model, X_test)
    save_model(best_model, threshold, "lightgbm.pkl")
    return best_model
