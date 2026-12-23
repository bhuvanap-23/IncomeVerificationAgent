"""Training and inference share exactly the same history features."""

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer
from xgboost import DMatrix, XGBClassifier

ROOT = Path(__file__).resolve().parent
W = ROOT / "weights"
LABELS = [
    "salary",
    "gig",
    "freelance",
    "internal",
    "refund",
    "personal",
    "loan",
    "other",
]


@lru_cache
def encoder():
    t = Tokenizer.from_file(str(W / "tokenizer.json"))
    t.enable_truncation(max_length=64)
    t.enable_padding(pad_id=0, pad_token="[PAD]")
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    return t, ort.InferenceSession(
        str(W / "model_quint8_avx2.onnx"),
        sess_options=o,
        providers=["CPUExecutionProvider"],
    )


def embeddings(texts):
    t, m = encoder()
    outputs = []
    for start in range(0, len(texts), 64):
        batch = t.encode_batch(texts[start : start + 64])
        x = {
            k: np.array([getattr(b, v) for b in batch], dtype=np.int64)
            for k, v in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        mask = x["attention_mask"][:, :, None]
        h = m.run(None, {i.name: x[i.name] for i in m.get_inputs()})[0]
        z = (h * mask).sum(axis=1) / mask.sum(axis=1)
        outputs.append(z / np.maximum(1e-9, np.linalg.norm(z, axis=1, keepdims=True)))
    return np.vstack(outputs).astype("float32")


TRAIN = [
    "PAYROLL ACH|DIRECT PAY SALARY|EMPLOYEE WAGES|PAYCHECK",
    "DRIVER PAYOUT|COURIER EARNINGS|RIDES GIG|DELIVERY PARTNER",
    "INVOICE PAYMENT|CONTRACT SERVICES|CONSULTING INVOICE|FREELANCE",
    "OWN XFER|INTERNAL TRANSFER|TRANSFER SAVINGS|MY ACCT XFER",
    "PURCHASE REFUND|MERCHANT RETURN|CARD REFUND|REVERSAL",
    "FRIEND PAYMENT|P2P GIFT|FAMILY ZELLE|PEER TRANSFER",
    "LOAN DISBURSEMENT|BORROWING|LOAN PROCEEDS|CREDIT ADVANCE",
    "OTHER CREDIT|INTEREST|CARD PURCHASE|CASHBACK",
]
TEST = [
    "MONTHLY PAYROLL|WAGE DEPOSIT",
    "GIG DRIVER EARNINGS|COURIER PAYMENT",
    "FREELANCE SERVICES|INVOICE SETTLED",
    "XFER OWN ACCOUNT|INTERNAL MOVE",
    "REFUND ISSUED|RETURN OF PURCHASE",
    "ZELLE FRIEND|PERSONAL GIFT",
    "LOAN FUNDING|DISBURSED LOAN",
    "BANK INTEREST|CASH BACK",
]


def generate(
    test, seed=None, n=None, phrases=None, prefix=None, generic=None, opaque=0.1
):
    rng = random.Random(72 + int(test) if seed is None else seed)
    names = (
        "Maple Coast Frost Sky Elm Cove Harbor Delta"
        if test
        else "Acorn Cedar Marble Rose Echo Birch Lake Sun Hill Ocean Terra Stone Valley Jet Tulip Jade Mint Cloud Dash Elmwood"
    ).split()
    if prefix:
        names = [f"{prefix}corp{z}" for z in range(50)]
    rows = []
    for j, count in enumerate([250, 150, 100, 150, 100, 100, 50, 100]):
        for k in range(
            count * n // 1000 if n else (count // 5 if test else count * 4 // 5)
        ):
            name = rng.choice(names)
            desc = (
                name
                + " "
                + rng.choice((phrases or (TEST if test else TRAIN))[j].split("|"))
            )
            if rng.random() < opaque:
                desc = (
                    name + " " + (generic or ("BANK CREDIT" if test else "ACH CREDIT"))
                )
            date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=rng.randrange(25))
            step = rng.choice([7, 14, 15, 30])
            base = rng.randint(
                *[
                    (600, 5500),
                    (50, 1800),
                    (200, 4500),
                    (50, 3000),
                    (5, 700),
                    (20, 1300),
                    (500, 9000),
                    (2, 500),
                ][j]
            )
            for i in range(10):
                cents = (
                    round(100 * base * rng.uniform(0.98, 1.02))
                    if j == 0
                    else round(100 * base * rng.uniform(0.25, 1.75))
                )
                if j in (3, 7) and rng.random() < 0.4:
                    cents = -cents
                rows.append(
                    (
                        str(len(rows)),
                        f"{prefix or chr(97 + int(test))}_{len(rows) // 10}",
                        "bank",
                        name,
                        date,
                        desc,
                        cents,
                        j,
                    )
                )
                date += pd.Timedelta(
                    days=step
                    if j == 0 or (j == 1 and rng.random() < 0.7)
                    else rng.randint(1, 50)
                )
    return pd.DataFrame(
        rows, columns="id owner account source date description cents label".split()
    )


@lru_cache
def classifier():
    m = XGBClassifier(n_jobs=2)
    m.load_model(W / "classifier.ubj")
    return m


def predict(d):
    x = features(d)
    p = classifier().predict_proba(x)
    return d.assign(
        category=[LABELS[i] for i in p.argmax(1)], confidence=p.max(1).astype(float)
    )


# Domain indicators are input features, never forced decisions. Prefer precise terms to broad tokens.
import re

CONCEPTS = [
    r"payroll|salary|wage|paycheck|paystub|pay\s?slip|employee|direct pay|compensation",
    r"driver|rides?|gig|courier|delivery|ride.?share|dasher",
    r"freelanc|consult|contract|invoice|billing|client|self employ",
    r"internal|\bown\b|xfer|between accounts|acct|to savings|account sweep|account move",
    r"refund|return|revers|rebate|reimburse",
    r"friend|p2p|peer|family|gift|zelle|venmo",
    r"loan|borrow|lending|lender|advance|drawdown",
    r"interest|cash\s?back|rewards?|card (purchase|charge|spend)|dividend|debit pos",
]
HISTORY = [
    "amount",
    "count",
    "mean",
    "minimum",
    "maximum",
    "std ratio",
    "out share",
    "mean gap",
    "gap std",
    "regular gaps",
    "repeat gap",
    "recent delta",
    "spread",
    "max gap",
]
NUM = (
    ["cue " + label for label in LABELS]
    + ["similarity " + label for label in LABELS]
    + HISTORY
)
NAMES = NUM


def normalize(desc, source):
    text = desc.casefold()
    name = source.casefold()
    if text.startswith(name + " "):
        text = text[len(name) :].strip()
    return re.sub(r"[^a-z0-9 ]", " ", text).strip() or "unknown"


@lru_cache
def prototypes():
    vectors = embeddings([y for p in TRAIN for y in p.lower().split("|")])
    return vectors.reshape(8, 4, -1)


@lru_cache(maxsize=512)
def single(text):
    return embeddings([text])[0]


def language(d):
    texts, inv = np.unique(
        [normalize(a, b) for a, b in zip(d.description, d.source)], return_inverse=True
    )
    binary = np.array([[bool(re.search(p, t)) for p in CONCEPTS] for t in texts])
    sem = (
        (np.vstack([single(t) for t in texts]) @ prototypes().reshape(32, -1).T)
        .reshape(-1, 8, 4)
        .max(axis=2)
    )
    # Banking boilerplate is a missing description, not a semantic signal.
    vague = {
        "ach",
        "transfercredit",
        "money",
        "payment",
        "credit",
        "bank",
        "posted",
        "deposit",
        "electronic",
        "received",
        "unknown",
        "funds",
        "transaction",
        "direct",
        "online",
        "pending",
        "withdrawal",
        "debit",
        "incoming",
        "outgoing",
    }
    sem[[set(t.split()) <= vague for t in texts]] = 0
    return np.column_stack((binary, sem))[inv]


def history(d):
    # Every window ends at the current transaction. IDs are not used as inputs.
    s = d.reset_index(drop=True).sort_values(["date", "id"], kind="stable").copy()
    s["v"] = s.cents.abs() / 100
    s["v2"] = s.v**2
    s["negative"] = (s.cents < 0).astype(float)
    g = s.groupby(["owner", "account", "source"], sort=False)
    from datetime import date

    # Training frames contain timestamps. App inputs are validated ISO strings.
    s["ordinal"] = [
        (date.fromisoformat(x) if isinstance(x, str) else x).toordinal() for x in s.date
    ]
    s["gap"] = g.ordinal.diff().fillna(0)
    s["gap2"] = s.gap**2
    s["periodic"] = s.gap.isin([7, 14, 15, 28, 29, 30, 31]).astype(float)
    s["repeated"] = s.gap.eq(g.gap.shift()).astype(float)
    n = g.cumcount() + 1
    k = (n - 1).clip(lower=1)
    mu = g.v.cumsum() / n
    mn = g.v.cummin()
    mx = g.v.cummax()
    avg = g.gap.cumsum() / k
    h = pd.concat(
        [
            s.v,
            n,
            mu,
            mn,
            mx,
            (g.v2.cumsum() / n - mu**2).clip(lower=0) ** 0.5 / mu.clip(lower=0.01),
            g.negative.cumsum() / n,
            avg,
            (g.gap2.cumsum() / k - avg**2).clip(lower=0) ** 0.5,
            g.periodic.cumsum() / k,
            g.repeated.cumsum() / k,
            g.v.diff().abs().fillna(0) / mu.clip(lower=0.01),
            (mx - mn) / mu.clip(lower=0.01),
            g.gap.cummax(),
        ],
        axis=1,
    )
    return h.sort_index().values


def features(d):
    return np.column_stack((language(d), history(d))).astype("float32")


def explain(d, index):
    x = features(d)[[index]]
    m = classifier()
    k = int(m.predict(x)[0])
    shap = m.get_booster().predict(DMatrix(x), pred_contribs=True)[0, k]
    return {
        **dict(zip(NUM, map(float, shap[:-1]))),
        "base": float(shap[-1]),
        "margin": float(shap.sum()),
    }


if __name__ == "__main__":
    from benchmark import train

    train()
