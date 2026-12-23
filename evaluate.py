"""Run after fitting. Predictions include ALL rows with no abstentions."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from benchmark import dataset, dev, scores
from design import batch
from ml import LABELS, ROOT, W, classifier, features, generate
from original import ml as legacy

OUT = ROOT / "results"


def report(y, p):
    m = classification_report(
        y,
        p,
        labels=list(range(8)),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    m["matrix"] = confusion_matrix(y, p, labels=list(range(8))).tolist()
    return m


def intervals(d, p):
    # Bootstrap grouped by individual histories, not independent repeated deposits.
    codes = pd.factorize(d.owner)[0]
    tables = np.zeros((max(codes) + 1, 8, 8), dtype=np.int64)
    np.add.at(tables, (codes, d.label.to_numpy(), p), 1)
    rng = np.random.default_rng(56)
    stats = []
    for _ in range(1500):
        m = tables[rng.integers(len(tables), size=len(tables))].sum(axis=0)
        stats.append(
            (
                m.trace() / m.sum(),
                np.mean(
                    2 * m.diagonal() / np.maximum(1, m.sum(axis=0) + m.sum(axis=1))
                ),
            )
        )
    return np.quantile(stats, [0.025, 0.975], axis=0).T.tolist()


def cohort(group):
    if group == "original":
        return generate(True)
    start = 800 if group == "fresh" else 900
    d = pd.concat(
        [batch(i, group) for i in range(start, start + 10)], ignore_index=True
    )
    if group == "shift":
        rng = np.random.default_rng(1234)
        d.date += pd.to_timedelta(rng.integers(-2, 3, len(d)), unit="D")
        d.cents = (d.cents * rng.uniform(0.92, 1.08, len(d))).round().astype(int)
    return d


def evaluate():
    a = dataset()
    b = dev()
    used = set(a.source) | set(b.source)
    owners = set(a.owner) | set(b.owner)
    v = TfidfVectorizer(ngram_range=(1, 2))
    orig = generate(False)
    lr = LogisticRegression(max_iter=500).fit(v.fit_transform(orig.description), orig.label)
    details = {
        "sha256": hashlib.sha256((W / "classifier.ubj").read_bytes()).hexdigest()
    }
    # Exact original inference batching for the historical score.
    olda, oldb = legacy.generate(False), legacy.generate(True)
    x = legacy.features(
        pd.concat([olda, oldb.assign(owner="test" + oldb.owner)], ignore_index=True)
    )
    op = legacy.classifier().predict(x)
    assert (op[len(olda) :] != oldb.label).sum() == 282
    details["original_fit"] = scores(olda.label, op[: len(olda)])
    for group in ["original", "fresh", "shift"]:
        d = cohort(group)
        assert not used.intersection(d.source) and not owners.intersection(d.owner)
        used.update(d.source)
        owners.update(d.owner)
        assert not set(a.description) & set(d.description)
        xx = features(d)
        p = classifier().predict(xx)
        ref = (
            op[len(olda) :]
            if group == "original"
            else legacy.classifier().predict(legacy.features(d))
        )
        m = {
            "Original XGBoost": report(d.label, ref),
            "IncomeIQ v2 XGBoost": report(d.label, p),
            "Original TF-IDF + LR": report(
                d.label, lr.predict(v.transform(d.description))
            ),
        }
        (OUT / f"{group}.json").write_text(json.dumps(m, indent=2))
        if group == "fresh":
            (OUT / "metrics.json").write_text(json.dumps(m, indent=2))
        vague = d.description.str.endswith(
            ("BANK CREDIT", "CREDIT POSTED", "RECEIVED MONEY")
        ).to_numpy()

        def counts(mask):
            return {
                "n": int(mask.sum()),
                "old_errors": int((d.label[mask] != ref[mask]).sum()),
                "new_errors": int((d.label[mask] != p[mask]).sum()),
            }

        parts = {
            "generic": counts(vague),
            "informative": counts(~vague),
            "first": counts(d.groupby("owner").cumcount().eq(0)),
            "overall": counts(np.ones(len(d), dtype=bool)),
        }
        if group != "original":
            parts["per_seed"] = [
                scores(d.label[idx], p[idx]) for idx in np.split(np.arange(len(p)), 10)
            ]
        isolated=d.assign(owner=np.arange(len(d)))
        parts["history_removed"]=scores(d.label,classifier().predict(features(isolated)))
        parts["owner_ci95"] = intervals(d, p)
        parts["new"] = scores(d.label, p)
        parts["old"] = scores(d.label, ref)
        print(group, parts, flush=True)
        details[group] = parts
        d.assign(v1=ref, v2=p).to_csv(OUT / f"{group}_predictions.csv.gz", index=False)
    (OUT / "validation.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    evaluate()
