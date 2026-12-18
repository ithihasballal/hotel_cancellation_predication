import sys

from src.utils import load_data, show_results
from src.linear_models import (train_simple_logistic_regression, train_logistic_regression,
                               train_logistic_regression_tuned)

ALL_GROUPS = ["linear"]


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

    if "linear" in groups:
        train_simple_logistic_regression(X_train, X_test, y_train, y_test)
        train_logistic_regression(X_train, X_test, y_train, y_test)
        train_logistic_regression_tuned(X_train, X_test, y_train, y_test)

    show_results()
