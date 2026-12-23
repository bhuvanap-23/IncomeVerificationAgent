import hashlib
import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from finance import money
from isolated import ROOT, invoke
from dotenv import load_dotenv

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
load_dotenv(ROOT / ".env")
from reports import render
from samples import CASES, sample


st.set_page_config(page_title="IncomeIQ | Verification", page_icon="◈", layout="wide")
st.markdown(
    """<style>
.block-container{padding-top:2.6rem;max-width:1440px}
[data-testid=stMetric]{padding:14px 18px;border:1px solid #dae5e5;border-radius:14px;background:#f7fbfb}
[data-testid=stMetricValue]{font-size:1.55rem;color:#103650}
h1,h2,h3{letter-spacing:-.035em}
</style>""",
    unsafe_allow_html=True,
)


def download(*args, **kwargs):
    return st.download_button(*args, on_click="ignore", **kwargs)


with st.sidebar:
    st.title("◈ IncomeIQ")
    st.caption("VERIFICATION WORKSPACE   /   USD")
    case = st.selectbox("Select a case", CASES + ["Upload files"], index=1)
    if case in CASES:
        data, pdf = sample(CASES.index(case) + 1)
        st.caption("Six months of synthetic transactions")
        download("Example CSV", data, "transactions.csv")
        if pdf:
            download("Example pay statements", pdf, "paystubs.pdf")
    else:
        st.caption("Use synthetic files only. Follow the example CSV and PDF layouts.")
        a = st.file_uploader("Transactions", ["csv"])
        b = st.file_uploader("Pay statements (optional)", ["pdf"])
        data = a.getvalue() if a else None
        pdf = b.getvalue() if b else None
    remote = st.checkbox(
        "OpenAI assistance",
        disabled=not os.getenv("OPENAI_API_KEY"),
        help="Send aggregated checks only. Requires OPENAI_API_KEY.",
    )
    save = st.checkbox("Save run to local SQLite", value=case in CASES)
    clicked = st.button("Run verification", type="primary", width="stretch")
    st.divider()
    st.caption(
        "Local prototype • MiniLM + XGBoost\n\nUse for demonstrations only. No lending decisions."
    )
st.caption(
    "INCOME ANALYSIS    /    " + ("SYNTHETIC DEMO" if case in CASES else "FILE REVIEW")
)
panel = st.empty()
if not data:
    st.info("Choose a CSV in the sidebar.")
    st.stop()
if len(data) > 2000000 or len(pdf or b"") > 10000000:
    st.error("Maximum 2 MB CSV and 10 MB PDF.")
    st.stop()
key = (hashlib.sha256(data + (pdf or b"")).hexdigest(), remote, save)
if clicked or (case in CASES and key != st.session_state.get("key")):
    panel.info("Loading current case…")
    with st.spinner("Checking the evidence…"):
        try:
            st.session_state.result = invoke(data, pdf, remote, save)
            st.session_state.worker_error = None
            st.session_state.key = key
        except Exception as e:
            st.session_state.key = None
            if case not in CASES:
                st.error(str(e))
                st.stop()
            st.session_state.worker_error = str(e)
            st.session_state.result = json.loads(
                (ROOT / "results" / f"{CASES.index(case) + 1}.json").read_text()
            )
            st.session_state.key = key
if key != st.session_state.get("key"):
    st.info("Select Run verification to analyze the files.")
    st.stop()
with panel.container():
    st.title(case)
    if st.session_state.worker_error:
        st.error(st.session_state.worker_error)
        st.warning(
            "Saved demo only. Live verification failed. No new result was saved. Choose Run verification to retry."
        )
    else:
        st.caption("Live verification · Run " + st.session_state.result["run_id"][:8])
    r = st.session_state.result
    s = r["summary"]
    d = pd.DataFrame(r["transactions"])
    if r["status"] == "SUPPORTED":
        st.success("Supported by uploaded evidence  ·  " + r["findings"]["E4"])
    else:
        st.warning(
            "Needs review  ·  "
            + next(
                (v for k, v in r["findings"].items() if k.startswith("P")),
                r["issues"][0],
            )
        )
    cols = st.columns(4)
    for col, (name, v) in zip(
        cols,
        [
            ("Observed deposits¹", money(s["earned"])),
            ("Annualized gross²", money(r["annual_gross"])),
            (
                "Net payroll estimate / yr",
                money(s["annual_net"]) if not r["issues"] else "Review",
            ),
            ("Monthly variability", f"{s['cv']:.1%}" if s["cv"] != None else "—"),
        ],
    ):
        col.metric(name, v)
    st.caption(
        "¹ Earnings only, for the period shown.   ² Based on stated pay frequency.   •   "
        + r["mode"]
        + "   •   "
        + r["time"][:10]
    )
    tabs = st.tabs(
        ["Overview", "Transactions", "Documents", "Investigation", "ML evaluation"]
    )
    with tabs[0]:
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Monthly earnings deposits")
            m = pd.DataFrame(
                {
                    "Month": list(s["monthly"]),
                    "USD": [v / 100 for v in s["monthly"].values()],
                }
            )
            fig = px.bar(
                m,
                x="Month",
                y="USD",
                color_discrete_sequence=["#087f78"],
                text_auto=",.0f",
            )
            fig.update_layout(
                height=285,
                margin=dict(t=15, b=15, l=5, r=5),
                xaxis_title=None,
                yaxis_tickprefix="$",
                xaxis_type="category",
            )
            st.plotly_chart(fig, width="stretch")
            source = (
                d[d.treatment == "earnings"]
                .groupby(["source", "category"])
                .cents.sum()
                .map(money)
                .rename("Deposits")
            )
            st.dataframe(source.reset_index(), hide_index=True, width="stretch")
        with right:
            st.subheader("Evidence summary")
            for k, v in list(r["findings"].items())[:6]:
                st.write(f"**{k}**  ·  ", v)
            st.caption("Payroll cadence  /  " + s["frequency"])
            download(
                "Download PDF",
                render(r),
                "IncomeIQ.pdf",
                "application/pdf",
                type="primary",
            )
            download(
                "Download JSON",
                json.dumps(r, indent=2),
                "IncomeIQ.json",
                "application/json",
            )
    with tabs[1]:
        q = st.text_input("Search by description, source or ID")
        table = d[
            d[["description", "source", "id"]]
            .agg(" ".join, axis=1)
            .str.contains(q, regex=False, case=False)
        ]
        st.dataframe(table.drop(columns="cents"), hide_index=True, width="stretch")
        st.subheader("Why this prediction?")
        if not table.empty:
            tid = st.selectbox("Transaction", table.id)
            j = int(d.index[d.id == tid][0])
            st.caption(
                "TreeSHAP contributions for "
                + d.category[j]
                + ". Positive values raise the raw class score. Cue features capture wording, similarities use MiniLM and history uses only observed rows."
            )
            if st.button(
                "Explain prediction", disabled=bool(st.session_state.worker_error)
            ):
                try:
                    with st.spinner("Computing TreeSHAP…"):
                        values = invoke(data, index=j)
                    st.dataframe(
                        pd.Series(values, name="Raw score").to_frame(), width="stretch"
                    )
                except RuntimeError as e:
                    st.error(str(e))
    with tabs[2]:
        st.subheader("Pay statements and deposits")
        if r["checks"]:

            def formatted_rows(records, fields):
                return pd.DataFrame(
                    [
                        {k: money(v) if k in fields else v for k, v in row.items()}
                        for row in records
                    ]
                )

            checks = formatted_rows(r["checks"], {"observed", "expected"})
            st.dataframe(checks, hide_index=True, width="stretch")
            stubs = formatted_rows(r["stubs"], {"gross", "net", "taxes", "deductions"})
            st.dataframe(stubs, hide_index=True, width="stretch")
        else:
            st.info("No usable pay statements. Upload the text PDF template.")
    with tabs[3]:
        st.subheader("Execution history")
        st.dataframe(pd.DataFrame(r["events"]), hide_index=True, width="stretch")
        st.json(r["findings"])
        if s["pairs"]:
            st.json({"excluded_transfer_pairs": s["pairs"]})
    with tabs[4]:
        st.subheader("Held-out synthetic benchmark")
        st.caption(
            "V2 trained on 123,000 rows including 80,000 generic examples. Scores do not establish real-world accuracy."
        )
        cohort = st.radio(
            "Evaluation data", ["Fresh", "Original", "Shift"], horizontal=True
        )
        st.caption(
            {
                "Fresh": "20,000 rows across ten new seeds. Includes familiar category terms and generic deposits.",
                "Original": "2,000 previously inspected rows. Treat as a regression check.",
                "Shift": "20,000 stress cases with different language and extra date and amount variability.",
            }[cohort]
        )
        scores = json.loads((ROOT / f"results/{cohort.lower()}.json").read_text())
        st.dataframe(
            pd.DataFrame(
                {
                    name: {
                        "Accuracy": v["accuracy"],
                        "Macro F1": v["macro avg"]["f1-score"],
                    }
                    for name, v in scores.items()
                }
            ).T
        )
        pick = st.selectbox("Inspect classifier", list(scores), index=1)
        v = scores[pick]
        st.dataframe(pd.DataFrame({k: v[k] for k in LABELS}).T)
        st.plotly_chart(
            px.imshow(
                v["matrix"],
                x=LABELS,
                y=LABELS,
                text_auto=True,
                color_continuous_scale="Teal",
                labels=dict(x="Predicted", y="Actual"),
            )
        )
