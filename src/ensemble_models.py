import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.metrics import roc_auc_score

from feature_engineering import build_preprocessor
from src.utils import (make_model, tune_model_random, find_best_threshold, evaluate_model,
                       save_model, get_feature_names, PLOT_FOLDER, RANDOM_STATE)
from src.explain import show_feature_importance, show_permutation_importance

def bagging_feature_importance(model):
   
    bag = model.named_steps["model"]
    total = np.zeros(len(get_feature_names(model)))
    for tree, cols in zip(bag.estimators_, bag.estimators_features_):
        total[cols] += tree.feature_importances_
    return total / len(bag.estimators_)


def train_bagging(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 10: BAGGING")
    print("=" * 60)

    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model = make_model(build_preprocessor(),
                       BaggingClassifier(estimator=base_tree, random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "model__n_estimators": [50, 100],
        "model__max_samples": [0.5, 0.8],          
        "model__max_features": [0.5, 1.0],      
        "model__estimator__min_samples_leaf": [5, 20],
    }
    search = tune_model_random("Bagging", model, param_grid, X_train, y_train, n_iter=5)
    best_model = search.best_estimator_

    bag = best_model.named_steps["model"]
    print("Trees: {} | each tree sees {} rows and {} of {} columns".format(
        len(bag.estimators_), int(bag.max_samples * len(X_train)),
        len(bag.estimators_features_[0]), len(get_feature_names(best_model))))

    show_feature_importance("Bagging", best_model, importances=bagging_feature_importance(best_model))
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Bagging", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_permutation_importance("Bagging", best_model, X_test, y_test, sample_size=5000)
    save_model(best_model, threshold, "bagging.pkl")
    return best_model

def train_adaboost(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 11: ADABOOST")
    print("=" * 60)

    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model = make_model(build_preprocessor(),
                       AdaBoostClassifier(estimator=base_tree, random_state=RANDOM_STATE))
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.1, 0.5, 1.0],
        "model__estimator__max_depth": [1, 2, 3],   # depth 1 = "stump" (one question)
    }
    search = tune_model_random("AdaBoost", model, param_grid, X_train, y_train, n_iter=5)
    best_model = search.best_estimator_

    ada = best_model.named_steps["model"]
    n = len(ada.estimators_)
    print("Trees: {}".format(n))
    print("Say (alpha) of first 5 trees: {}".format(np.round(ada.estimator_weights_[:5], 3)))
    print("Say (alpha) of last 5 trees : {}".format(np.round(ada.estimator_weights_[n - 5:n], 3)))
    print("Error of first 5 trees      : {}".format(np.round(ada.estimator_errors_[:5], 3)))
    print("Error of last 5 trees       : {}".format(np.round(ada.estimator_errors_[n - 5:n], 3)))
    print("-> later trees work on the 'hard' bookings, so their weighted error is close to 0.5")

    X_test_ready = best_model.named_steps["preprocessor"].transform(X_test)
    aucs = [roc_auc_score(y_test, p[:, 1]) for p in ada.staged_predict_proba(X_test_ready)]
    for k in [1, 10, 50, n]:
        print("  after {:>3} trees -> test ROC-AUC {:.4f}".format(k, aucs[k - 1]))
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, n + 1), aucs)
    plt.xlabel("number of trees")
    plt.ylabel("test ROC-AUC")
    plt.title("AdaBoost: ROC-AUC vs number of trees")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "adaboost_auc_vs_trees.png"))
    plt.close()

    show_feature_importance("AdaBoost", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("AdaBoost", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_permutation_importance("AdaBoost", best_model, X_test, y_test, sample_size=5000)
    save_model(best_model, threshold, "adaboost.pkl")
    return best_model
