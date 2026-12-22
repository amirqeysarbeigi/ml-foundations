"""Paired comparisons across splits, with separate fixed-split seed checks."""

import argparse
import json

import numpy as np
from methods import estimate, fit, sentiment
from scipy.special import expit
from sklearn.datasets import load_iris
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def compare(repeats=30):
    x, y = load_iris(return_X_y=True)
    splits = list(
        StratifiedShuffleSplit(n_splits=repeats, test_size=0.2, random_state=42).split(
            x, y
        )
    )

    def one(split, seed):
        i, j = split
        scores = {}
        models = {
            "tree": DecisionTreeClassifier(random_state=seed),
            "bagging": BaggingClassifier(n_estimators=50, random_state=seed),
            "forest": RandomForestClassifier(n_estimators=50, random_state=seed),
        }
        for name, model in models.items():
            model.fit(x[i], y[i])
            scores[name] = model.score(x[j], y[j])
        return scores, models["forest"]

    def summarize(rows):
        return {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "sd": float(np.std([r[k] for r in rows])),
            }
            for k in rows[0]
        }

    rows = [one(s, 7)[0] for s in splits]
    seeded = [one(splits[0], seed)[0] for seed in range(repeats)]
    i, j = splits[0]
    perm = permutation_importance(
        one(splits[0], 7)[1], x[j], y[j], n_repeats=10, random_state=42
    )
    # Separate binary task for the custom logistic model.
    scale = StandardScaler().fit(x[i])
    w, b = fit(scale.transform(x[i]), y[i] == 2)
    pred = expit(scale.transform(x[j]) @ w + b) >= 0.5
    return {
        "vary_split": summarize(rows),
        "vary_seed": summarize(seeded),
        "first_split_forest_permutation_drop": dict(
            zip(load_iris().feature_names, perm.importances_mean.tolist())
        ),
        "first_split_class_two_vs_rest_accuracy": float(np.mean(pred == (y[j] == 2))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sentiment")
    g.add_argument("--measurements", nargs="+", type=float)
    args = p.parse_args()
    result = (
        sentiment(args.sentiment)
        if args.sentiment
        else estimate(args.measurements)
        if args.measurements
        else compare()
    )
    print(json.dumps(result, indent=2))
