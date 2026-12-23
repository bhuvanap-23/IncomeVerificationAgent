"""Frozen v1 inference, with bundled encoder shared from parent."""

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from tokenizers import Tokenizer
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
W = ROOT.parent / "weights"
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
NUM = ["log amount", "day", "gap days", "amount variation", "recurring", "outgoing"]
NAMES = [f"context {i}" for i in range(384)] + NUM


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


def features(d):
    texts, idx = np.unique(d.description.to_numpy(), return_inverse=True)
    x = embeddings(texts.tolist())[idx]
    s = d.sort_values(["date", "id"]).copy()
    g = s.groupby(["owner", "account", "source"])
    s["gap"] = g.date.diff().dt.days.fillna(-1)
    prev = g.cents.shift()
    s["variation"] = ((s.cents - prev).abs() / prev.abs().clip(lower=1)).fillna(-1)
    s = s.loc[d.index]
    return np.column_stack(
        [
            x,
            np.log1p(s.cents.abs() / 100),
            s.date.dt.day,
            s.gap,
            s.variation,
            s.gap.between(5, 33),
            s.cents < 0,
        ]
    ).astype("float32")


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


def generate(test):
    rng = random.Random(72 + int(test))
    names = (
        "Maple Coast Frost Sky Elm Cove Harbor Delta"
        if test
        else "Acorn Cedar Marble Rose Echo Birch Lake Sun Hill Ocean Terra Stone Valley Jet Tulip Jade Mint Cloud Dash Elmwood"
    ).split()
    rows = []
    for j, n in enumerate([250, 150, 100, 150, 100, 100, 50, 100]):
        for k in range(n // 5 if test else n * 4 // 5):
            name = rng.choice(names)
            desc = name + " " + rng.choice((TEST if test else TRAIN)[j].split("|"))
            if rng.random() < 0.1:
                desc = name + " " + ("BANK CREDIT" if test else "ACH CREDIT")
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
                    (str(len(rows)), f"{j}-{k}", "bank", name, date, desc, cents, j)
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
    m.load_model(ROOT / "classifier.ubj")
    return m
