import json
import sqlite3
from types import SimpleNamespace as NS

import pandas as pd
import pymupdf
import pytest

import ml
import workflow as wf
from finance import cadence, cents, read_csv
from reports import render
from samples import CASES, sample


@pytest.mark.parametrize(
    "i,total,decision",
    [
        (1, 4200000, "SUPPORTED"),
        (2, 4200000, "SUPPORTED"),
        (3, 1486800, "NEEDS_REVIEW"),
        (4, 4200000, "SUPPORTED"),
        (5, 4100000, "NEEDS_REVIEW"),
    ],
)
def test_end_to_end(tmp_path, i, total, decision):
    db = tmp_path / "runs.db"
    r = wf.run(*sample(i), db=db)
    assert r["summary"]["earned"] == total and r["status"] == decision
    assert any(e["agent"] == "Investigation" for e in r["events"]) == (i != 1)
    if i == 1:
        assert r["annual_gross"] == 12000000 and r["summary"]["annual_net"] == 8400000
    if i == 2:
        assert len(r["checks"]) == 12 and all(
            len(x["ids"]) == 2 and x["status"] == "split" for x in r["checks"]
        )
    if i == 3:
        assert r["annual_gross"] is None and r["summary"]["cv"] > 0.2
    if i == 4:
        assert len(r["summary"]["pairs"]) == 6
    if i == 5:
        x = r["checks"][-1]
        assert x["status"] == "mismatch" and x["expected"] - x["observed"] == 100000
    with sqlite3.connect(db) as c:
        assert json.loads(c.execute("select report from runs").fetchone()[0]) == r
    with pymupdf.open(stream=render(r), filetype="pdf") as p:
        assert decision in p[0].get_text()
        if i == 5:
            assert "$1,000.00" in p[0].get_text()


@pytest.mark.parametrize(
    "freq,name",
    [("7D", "weekly"), ("14D", "biweekly"), ("MS", "monthly"), ("SMS", "semimonthly")],
)
def test_frequency(freq, name):
    assert cadence(pd.date_range("2026-01-01", periods=8, freq=freq)) == name


@pytest.mark.parametrize("pdf", [None, b"unreadable"])
def test_bad_pdf(pdf):
    assert wf.run(sample(1)[0], pdf)["status"] == "NEEDS_REVIEW"


def test_duplicate():
    data, p = sample(1)
    first = data.splitlines()[1]
    assert wf.run(data + first + b"\n", p)["summary"]["earned"] == 4200000
    with pytest.raises(ValueError):
        read_csv(data + first.replace(b"3500", b"3000"))
    assert (
        wf.run(data + first.replace(b"T001", b"REPEAT"), p)["status"] == "NEEDS_REVIEW"
    )


def test_ambiguous():
    data, p = sample(2)
    extra = (
        data.splitlines()[2].replace(b"T002", b"Extra").replace(b"savings", b"third")
    )
    r = wf.run(data + extra + b"\n", p)
    assert r["checks"][0]["status"] == "ambiguous" and r["status"] == "NEEDS_REVIEW"


def test_missing():
    data, p = sample(1)
    r = wf.run(b"\n".join(x for x in data.splitlines() if not x.startswith(b"T001")), p)
    assert r["checks"][0]["status"] == "missing" and r["status"] == "NEEDS_REVIEW"


def test_money():
    assert cents("$1,234.56") == 123456
    for bad in ["0.123", "NaN", "1e3"]:
        with pytest.raises(ValueError):
            cents(bad)


def test_shap():
    d = read_csv(sample(1)[0])
    score = ml.explain(d, 0)
    margin = ml.classifier().predict(ml.features(d)[[0]], output_margin=True).max()
    assert score["margin"] == pytest.approx(float(margin), abs=1e-4)


def test_holdout():
    train, test = ml.generate(False), ml.generate(True)
    assert (len(train), len(test)) == (8000, 2000)
    assert not set(train.description) & set(test.description)
    assert not set(train.source) & set(test.source)


def test_mock_remote(monkeypatch):
    calls = []

    def call(**kw):
        text = kw["messages"][0]["content"]
        assert "Orchid" not in text and "3500" not in text
        calls.append(text)
        tc = NS(id="1", function=NS(name="detect_split_salary", arguments="{}"))
        msg = NS(
            tool_calls=[tc] if len(calls) == 1 else [],
            model_dump=lambda **k: {"role": "assistant"},
            content='{"order":["E2","E1","E4"]}',
        )
        return NS(choices=[NS(message=msg)])

    monkeypatch.setattr(wf, "client", lambda: call)
    r = wf.run(*sample(2), remote=True)
    assert (
        r["mode"] == "OpenAI assisted"
        and len(calls) == 3
        and list(r["findings"])[0] == "E2"
    )


def test_unavailable(monkeypatch):
    def fail():
        raise RuntimeError

    monkeypatch.setattr(wf, "client", fail)
    r = wf.run(*sample(5), remote=True)
    assert r["mode"] == "Local rules" and r["status"] == "NEEDS_REVIEW"


def test_invalid_tool():
    def bad(**kw):
        tc = NS(function=NS(name="arbitrary", arguments="{}"))
        return NS(choices=[NS(message=NS(tool_calls=[tc]))])

    with pytest.raises(ValueError):
        wf.choose({"compare_paystub_and_deposits": {}}, bad)


def test_ui():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ml.ROOT / "app.py"), default_timeout=50).run()
    for i, case in enumerate(CASES, 1):
        app.sidebar.selectbox[0].select(case).run()
        assert not app.exception and not app.error and len(app.tabs) == 5
        assert app.session_state.result["status"] == (
            "NEEDS_REVIEW" if i in (3, 5) else "SUPPORTED"
        )


def test_future_changes_do_not_affect_history():
    import numpy as np

    d = read_csv(sample(1)[0])
    x = ml.features(d)
    d.loc[d.index[-1], ["description", "cents"]] = ["A new employer", 500000]
    np.testing.assert_allclose(x[:-1], ml.features(d)[:-1], atol=1e-6)


def test_owner_and_label_are_not_predictors():
    import numpy as np

    d = ml.generate(True).iloc[:30].copy()
    renamed = d.assign(
        owner=d.owner.map({x: f"anonymous{i}" for i, x in enumerate(d.owner.unique())}),
        label=0,
    )
    np.testing.assert_allclose(ml.features(d), ml.features(renamed))


def test_benchmark_artifacts():
    import hashlib

    from sklearn.metrics import accuracy_score, f1_score

    info = json.loads((ml.ROOT / "results/validation.json").read_text())
    assert (
        info["sha256"]
        == hashlib.sha256((ml.W / "classifier.ubj").read_bytes()).hexdigest()
    )
    seen = set()
    for group, n in [("original", 2000), ("fresh", 20000), ("shift", 20000)]:
        d = pd.read_csv(ml.ROOT / f"results/{group}_predictions.csv.gz")
        assert not seen.intersection(d.source)
        seen.update(d.source)
        assert len(d) == n and d.v2.notna().all()
        assert accuracy_score(d.label, d.v2) == pytest.approx(
            info[group]["new"]["accuracy"]
        )
        assert f1_score(d.label, d.v2, average="macro") == pytest.approx(
            info[group]["new"]["macro_f1"]
        )


def test_reduced_salary():
    r = wf.run(*sample(5))
    assert (
        next(x for x in r["transactions"] if x["id"] == "T022")["category"] == "salary"
    )
    assert r["status"] == "NEEDS_REVIEW"
