"""Tune on development sources only. Evaluate both frozen cohorts in evaluate.py."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from design import batch
from ml import ROOT, W, features, generate


def varied():
    # Add realistic timing and amount noise to ALL categories with descriptive text.
    x=batch(103,n=1500,opaque=0)
    rng=np.random.default_rng(25)
    x.cents=(x.cents*rng.uniform(.55,1.45,len(x))).round().astype(int)
    x.date+=pd.to_timedelta(rng.integers(-3,4,len(x)),unit='D')
    return x

def dataset():
    return pd.concat(
        [generate(False), batch(101, n=2000), batch(102, n=8000, opaque=1),varied()],
        ignore_index=True,
    )


def dev():
    return pd.concat([batch(i, "dev") for i in range(200, 205)], ignore_index=True)


def scores(y, p):
    return dict(
        accuracy=float(accuracy_score(y, p)),
        macro_f1=float(
            f1_score(y, p, average="macro", labels=list(range(8)), zero_division=0)
        ),
    )


def train():
    a = dataset()
    val = dev()
    assert not set(a.source) & set(val.source)
    xa, xv = features(a), features(val)
    best = -1
    stats = []
    for depth in [5]:
        m = XGBClassifier(
            n_estimators=85,
            max_depth=depth,
            learning_rate=0.15,
            min_child_weight=12,
            reg_lambda=6,
            subsample=0.85,
            n_jobs=4,
            tree_method="hist",
            random_state=28,
        )
        m.fit(xa, a.label)
        res = scores(val.label, m.predict(xv))
        validation = {
            "depth": depth,
            "development": res,
            "training": scores(a.label, m.predict(xa)),
            "natural_train": scores(a.label[:28000], m.predict(xa[:28000])),
        }
        print(validation, flush=True)
        stats.append(validation)
        if res["macro_f1"] > best:
            best = res["macro_f1"]
            m.save_model(W / "classifier.ubj")
    (ROOT / "results/selection.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    train()
