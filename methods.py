"""Likelihood, supervised word counts and regularized logistic regression."""

import csv
import re
from collections import Counter

import numpy as np
from scipy.special import expit
from scipy.stats import invgamma, norm
from sklearn.model_selection import train_test_split


def estimate(values):
    a = np.asarray(values, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Provide finite measurements")
    weights = np.linspace(1, 200, 100)
    errors = np.linspace(0.1, 50, 100)
    prior = np.add.outer(invgamma(3).logpdf(errors), norm(70, 5).logpdf(weights))
    likelihood = norm.logpdf(
        a.ravel(), weights[None, :, None], errors[:, None, None]
    ).sum(axis=-1)

    def best(grid):
        return float(weights[np.unravel_index(grid.argmax(), grid.shape)[1]])

    return {"mle": best(likelihood), "map": best(likelihood + prior)}


def cost_gradient(x, y, w, b, reg=0.1):
    logits = x @ w + b
    cost = np.mean(np.logaddexp(0, logits) - y * logits) + reg / 2 * (w @ w)
    df = expit(logits) - y
    dw = x.T @ df / len(x) + reg * w
    db = df.mean()
    return cost, dw, db


def fit(x, y, steps=500, rate=0.1, reg=0.1):
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(steps):
        _, dw, db = cost_gradient(x, y, w, b, reg)
        w = w - rate * dw
        b = b - rate * db
    return w, b


def words(text):
    return re.findall(r"\w+", text.casefold())


def frequencies(texts, labels):
    result = [Counter(), Counter()]
    for text, label in zip(texts, labels, strict=True):
        result[label].update(words(text))
    return result


def features(texts, counts):
    x = np.array(
        [[sum(c[t] for t in words(s)) for c in counts] for s in texts], dtype=float
    )
    return x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))


def sentiment(path):
    unique = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = " ".join(words(row["text"]))
            label = int(row["label"])
            if not key or label not in (0, 1) or unique.get(key, label) != label:
                raise ValueError("Empty text, invalid or conflicting labels")
            unique[key] = label
    texts = np.array(list(unique))
    labels = np.array(list(unique.values()))
    train, test = train_test_split(
        np.arange(len(texts)), test_size=0.2, stratify=labels, random_state=42
    )
    vocab, model = train_test_split(
        train, test_size=0.5, stratify=labels[train], random_state=42
    )
    counts = frequencies(texts[vocab], labels[vocab])
    w, b = fit(features(texts[model], counts), labels[model])
    predictions = expit(features(texts[test], counts) @ w + b) >= 0.5
    return {
        "n_test": len(test),
        "accuracy": float(np.mean(predictions == labels[test])),
    }
