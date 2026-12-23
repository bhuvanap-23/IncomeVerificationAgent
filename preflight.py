"""Exercise live inference in an isolated interpreter, without the UI or cached results."""

import sys
from isolated import invoke
from samples import sample

if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12):
        sys.exit("Please use bash run.sh for a Python 3.12 environment.")
    print("Checking real CSV and PDF parsing and live XGBoost predictions…", flush=True)
    try:
        r = invoke(*sample(2), remote=False, save=False)
    except Exception as e:
        sys.exit(f"Live verification failed before startup. {e}")
    if (
        r.get("status") != "SUPPORTED"
        or len(r["checks"]) != 12
        or not all(c["status"] == "split" for c in r["checks"])
        or r["summary"]["earned"] != 4200000
    ):
        sys.exit(
            "Unexpected split payroll result. Check the sample files and bundled model."
        )
    print("LIVE CHECK PASSED • 12 split pay periods • $42,000.00", flush=True)
