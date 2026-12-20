import sys

from src.utils import load_data, show_results
from src.linear_models import (train_simple_logistic_regression, train_logistic_regression,
                               train_logistic_regression_tuned)
from src.simple_models import train_knn, train_naive_bayes, train_svm
from src.tree_models import train_decision_tree, train_random_forest, train_extra_trees
from src.ensemble_models import train_bagging, train_adaboost
from src.boosting_models import train_gradient_boosting, train_xgboost, train_lightgbm
from src.final_comparison import run_final_comparison

ALL_GROUPS = ["linear", "simple", "tree", "ensemble", "boosting", "final"]


def get_groups_to_run():
    groups = sys.argv[1:]
    if len(groups) == 0:
        return ALL_GROUPS
    for g in groups:
        if g not in ALL_GROUPS:
            print("Unknown group:", g, "| choose from:", ALL_GROUPS)
            sys.exit(1)
    return groups


if __name__ == "__main__":
    groups = get_groups_to_run()
    print("Training groups:", groups)

    X_train, X_test, y_train, y_test = load_data()
    trained = False

    if "linear" in groups:
        trained = True
        train_simple_logistic_regression(X_train, X_test, y_train, y_test)
        train_logistic_regression(X_train, X_test, y_train, y_test)
        train_logistic_regression_tuned(X_train, X_test, y_train, y_test)

    if "simple" in groups:
        trained = True
        train_knn(X_train, X_test, y_train, y_test)
        train_naive_bayes(X_train, X_test, y_train, y_test)
        train_svm(X_train, X_test, y_train, y_test)

    if "tree" in groups:
        trained = True
        train_decision_tree(X_train, X_test, y_train, y_test)
        train_random_forest(X_train, X_test, y_train, y_test)
        train_extra_trees(X_train, X_test, y_train, y_test)

    if "ensemble" in groups:
        trained = True
        train_bagging(X_train, X_test, y_train, y_test)
        train_adaboost(X_train, X_test, y_train, y_test)

    if "boosting" in groups:
        trained = True
        train_gradient_boosting(X_train, X_test, y_train, y_test)
        train_xgboost(X_train, X_test, y_train, y_test)
        train_lightgbm(X_train, X_test, y_train, y_test)

    if trained:
        show_results()

    if "final" in groups:
        run_final_comparison()
