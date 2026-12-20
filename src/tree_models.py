import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score

from feature_engineering import build_preprocessor
from src.utils import (make_model, tune_model, tune_model_random, find_best_threshold,
                       evaluate_model, save_model, get_feature_names, PLOT_FOLDER, RANDOM_STATE)
from src.explain import show_feature_importance, show_permutation_importance

def train_decision_tree(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 7: DECISION TREE")
    print("=" * 60)

    full = make_model(build_preprocessor(), DecisionTreeClassifier(random_state=RANDOM_STATE))
    full.fit(X_train, y_train)
    tree = full.named_steps["model"]
    print("Tree with NO limits -> depth: {} | leaves: {}".format(tree.get_depth(), tree.get_n_leaves()))
    print("  Train ROC-AUC: {:.3f} | Test ROC-AUC: {:.3f} -> it memorises the training data".format(
        roc_auc_score(y_train, full.predict_proba(X_train)[:, 1]),
        roc_auc_score(y_test, full.predict_proba(X_test)[:, 1])))

    model = make_model(build_preprocessor(), DecisionTreeClassifier(random_state=RANDOM_STATE))
    param_grid = {
        "model__max_depth": [6, 8, 10, 12, 15],
        "model__min_samples_leaf": [20, 50, 100],
    }
    grid = tune_model("Decision Tree", model, param_grid, X_train, y_train)
    best_model = grid.best_estimator_

    tree = best_model.named_steps["model"]
    print("Tuned tree -> depth: {} | leaves: {}".format(tree.get_depth(), tree.get_n_leaves()))

    names = [n.replace("num__", "").replace("cat__", "") for n in get_feature_names(best_model)]
    print("\nFirst 3 levels of the tree (class 1 = cancelled, numbers are scaled values):")
    print(export_text(tree, feature_names=names, max_depth=2, show_weights=False, decimals=2))

    plt.figure(figsize=(22, 9))
    plot_tree(tree, feature_names=names, class_names=["not cancelled", "cancelled"],
              max_depth=2, filled=True, fontsize=9, proportion=True)
    plt.title("Decision Tree (first 3 levels)")
    plt.savefig(os.path.join(PLOT_FOLDER, "decision_tree_structure.png"))
    plt.close()

    show_feature_importance("Decision Tree", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Decision Tree", best_model, X_train, X_test, y_train, y_test, threshold, grid.best_score_)
    show_permutation_importance("Decision Tree", best_model, X_test, y_test)
    save_model(best_model, threshold, "decision_tree.pkl")
    return best_model

def train_random_forest(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 8: RANDOM FOREST")
    print("=" * 60)

    model = make_model(build_preprocessor(), RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "model__n_estimators": [200, 300],
        "model__max_depth": [None, 15, 25],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt", 0.2],
    }
    search = tune_model_random("Random Forest", model, param_grid, X_train, y_train, n_iter=6)
    best_model = search.best_estimator_

    forest = best_model.named_steps["model"]
    booking = best_model.named_steps["preprocessor"].transform(X_test.iloc[[0]])
    tree_probs = np.array([t.predict_proba(booking)[0, 1] for t in forest.estimators_])
    print("\nExample booking (actual: {}):".format("cancelled" if y_test.iloc[0] == 1 else "not cancelled"))
    print("  first 8 trees say: {}".format(np.round(tree_probs[:8], 2)))
    print("  trees saying > 0.5: {} of {}".format((tree_probs > 0.5).sum(), len(tree_probs)))
    print("  forest probability = average of all trees = {:.3f}".format(tree_probs.mean()))

    show_feature_importance("Random Forest", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Random Forest", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_permutation_importance("Random Forest", best_model, X_test, y_test, sample_size=5000)
    save_model(best_model, threshold, "random_forest.pkl")
    return best_model

def train_extra_trees(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("MODEL 9: EXTRA TREES")
    print("=" * 60)

    model = make_model(build_preprocessor(), ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=-1))
    param_grid = {
        "model__n_estimators": [200, 300],
        "model__max_depth": [None, 20, 30],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt", 0.2],
    }
    search = tune_model_random("Extra Trees", model, param_grid, X_train, y_train, n_iter=6)
    best_model = search.best_estimator_

    show_feature_importance("Extra Trees", best_model)
    threshold = find_best_threshold(best_model, X_train, y_train)
    evaluate_model("Extra Trees", best_model, X_train, X_test, y_train, y_test, threshold, search.best_score_)
    show_permutation_importance("Extra Trees", best_model, X_test, y_test, sample_size=5000)
    save_model(best_model, threshold, "extra_trees.pkl")
    return best_model
