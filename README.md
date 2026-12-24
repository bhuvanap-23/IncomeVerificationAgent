# IncomeIQ

IncomeIQ is an intelligent financial application that combines Machine Learning, Agentic AI and financial data analysis to automate income verification using bank transactions and paystubs.

The platform identifies income sources, calculates recurring earnings, detects discrepancies across multiple bank accounts and generates explainable verification reports.

## Architecture

IncomeIQ begins when a user uploads bank transactions and paystubs through a Streamlit dashboard. LangGraph orchestrates five agents, starting with transaction classification using MiniLM embeddings and XGBoost, followed by income analysis to identify recurring earnings, payment frequency and income stability. The document verification agent extracts paystub details and reconciles them against bank deposits. If discrepancies or split payments are detected, the investigation agent examines relevant evidence using optional LLM-driven tool selection. Finally, the reporting agent generates an explainable verification report, stores the results in SQLite when enabled, and displays the findings through an interactive dashboard with downloadable PDF and JSON reports.

<img width="1188" height="2958" alt="image" src="https://github.com/user-attachments/assets/8709757e-03a2-44bb-b27e-8ebdf41dbc42" />

## Get started

Unzip IncomeIQ_Mac and leave the old project intact. Stop any previous IncomeIQ server with Control+C. In Terminal, from Downloads, run

```bash
cd ~/Downloads/IncomeIQ_Mac
bash run.sh
```

The script uses a separate .venv312 environment. It finds a local Python 3.12 or uses uv to download a managed 3.12 runtime inside the project. If uv is missing, the script installs it inside .bootstrap using your existing python3. This does not replace system Python. The first install needs internet access. To use Homebrew instead of an automatic runtime download, install python@3.12 before starting.

Before starting the web server, the launcher calls the split payroll workflow on real input files from samples, without using saved results or external APIs. Wait for LIVE CHECK PASSED and READY. Open the printed address, normally http://127.0.0.1:8512. Keep Terminal open. Each fresh result shows a Live verification run ID. Use bash run.sh --check to test only the worker.

If installation fails, check that your Python is 3.12. The tested dependency resolution target is Apple Silicon macOS 15. The ONNX Runtime wheel requires macOS 14 or later on Apple Silicon. If the error mentions libomp.dylib, use brew install libomp and run bash run.sh again. For a runtime download failure use brew install python@3.12. Local execution tests were on Linux x86-64.

The crash report showed pandas native np_datetime code failing in the Python 3.14 environment originally selected. CSV and paystub ingestion now validate ISO dates using Python datetime.date. Inference uses ordinal day numbers for gaps and ISO strings for display. The worker can exercise every sample without pd.to_datetime. This change leaves the trained model untouched.

## Reproduce the checks

Run source .venv312/bin/activate first. Only the test command is needed to verify the delivered build. Generators overwrite the corresponding demo files.

```bash
python -m pytest -q
python samples.py  # regenerate transactions and PDF statements
python benchmark.py  # refit XGBoost
python evaluate.py   # refresh the benchmarks, predictions and model hash
python -m pytest -q  # check the updated artifacts
python reports.py  # regenerate local reports
```

The results folder contains each run as PDF and JSON by case number, a benchmark, test log and browser checks. All five scenarios cover January through June 2026. Amount fields in machine-readable reports use integer cents except the original CSV amount string, which is in USD.

| Case | What to inspect | Expected outcome |
|---|---|---|
| 1 Regular | $5,000 gross, $3,500 take-home paid twice monthly | All 12 checks matched, $120,000 annualized gross and $84,000 net |
| 2 Split | $2,500 checking and $1,000 savings per payday | 12 split matches across 24 credits, $42,000 observed |
| 3 Gig | $14,868 in variable receipts, no statement | Review, no salary extrapolation |
| 4 Transfers | Six $2,000 movements | Exclude $12,000 of internal credits, retain $42,000 |
| 5 Mismatch | P12 vs T022 | Review, $1,000 gap with the deposit correctly classified as salary |

## Bring a synthetic case

Choose Upload files and use the sample files as templates. Supply one person's own accounts in a UTF-8 CSV of at most 5,000 rows with headers `id,date,account,source,description,amount,reference`. Each ID must be unique. Use ISO dates, signed USD amounts with positive deposits, one canonical source per employer and a common reference for both sides of a transfer. The reference column can have blank cells. One text PDF page per pay period, up to 60 pages, with each item on a separate line as in samples/1.pdf. No images or OCR. Run verification after uploading.

The app records demo runs as JSON in runs.sqlite. Upload saving is opt-in. This is an unencrypted local store. Use only synthetic data. Stop the app and remove runs.sqlite to clear saved history. Do not expose this demo on a public network.

## Five LangGraph nodes

1. Transactions runs MiniLM with ONNX Runtime, then XGBoost over eight vocabulary cues, eight class similarities and fourteen transaction history features. Native TreeSHAP explains the winning class in raw margin units.
2. Income groups dated credits, identifies reciprocal transfers, and estimates payroll cadence and monthly variability. Variation is population standard deviation divided by mean, including missing months as zero inside the uploaded date range.
3. Documents extracts fields with PyMuPDF, validates gross less deductions and taxes against net and checks each deposit. Exact employer and pay date, no reused records, at most 12 candidates and four accounts per group. Ambiguity requires review.
4. Investigation runs conditionally for splits, transfers or flags. It inspects the evidence available from eight read-only checks. The local planner uses rules. Optional OpenAI tool selection can request up to eight distinct summaries. Straightforward matches skip this step.
5. Reporting uses evidence IDs and deterministic amounts. Optional OpenAI assistance prioritizes the evidence IDs. The backend validates the complete list and renders the findings. The model cannot change the decision, invent amounts or issue financial actions.

For optional API assistance copy .env.example to .env, add your key, choose an available tool-calling model, restart and enable the sidebar checkbox. This sends aggregate counts, cadence flags, variability, page codes, status and evidence IDs, excluding names, documents, transaction text and amounts. Requests can incur charges. Errors trigger a logged local fallback. Live calls were not exercised in this build. Tool selection and ordering were tested with mocked responses.

## Evaluation and limits

Read [VALIDATION.md](VALIDATION.md) for the error analysis, held-out results, stress test and limitations. Model scores are uncalibrated. The 0.55 review threshold is illustrative. In case 5 the final model correctly classifies the reduced deposit as salary, while the independent statement check still requires investigation.

The demo assumes verified account ownership, a single payroll employer and canonicalized sources. It cannot authenticate documents, infer missing accounts, distinguish all payroll schedules or establish income beyond the uploaded window. Different IDs with the same account, date, source and amount need review. Unlinked transfers and uncertain predictions may still cause errors. Earnings deposits can include gross gig receipts before expenses. Incomplete months can distort variability. No real banking integration, user authentication or credit decisions are included. See weights/NOTICE for MiniLM attribution.
