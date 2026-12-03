"""Model factory for the Question 2 classifiers (shared with Q4 and Q5)."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (SEED, make_linear_preprocessor, make_nb_preprocessor,
                    UnseenAwareCategoricalNB)


def build(family, **hp):
    if family == "Dummy":
        return Pipeline([("prep", make_linear_preprocessor()),
                         ("clf", DummyClassifier(strategy="most_frequent"))])
    if family == "LogReg":
        return Pipeline([("prep", make_linear_preprocessor()),
                         ("clf", LogisticRegression(C=hp["C"], class_weight=hp["class_weight"],
                                                    max_iter=5000, random_state=SEED))])
    if family == "CategoricalNB":
        return Pipeline([("prep", make_nb_preprocessor(n_bins=hp["n_bins"])),
                         ("clf", UnseenAwareCategoricalNB(alpha=hp["alpha"]))])
    if family == "GaussianNB":
        return Pipeline([("prep", make_linear_preprocessor()),
                         ("clf", GaussianNB(var_smoothing=hp["var_smoothing"]))])
    if family == "kNN":
        return Pipeline([("prep", make_linear_preprocessor()),
                         ("clf", KNeighborsClassifier(n_neighbors=hp["n_neighbors"],
                                                      weights=hp["weights"], p=hp["p"],
                                                      n_jobs=-1))])
    raise ValueError(family)
