"""Run native model libraries in a separate interpreter from the Streamlit server."""

import base64
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def invoke(data, pdf=None, remote=False, save=False, index=None):
    req = dict(
        csv=base64.b64encode(data).decode(),
        pdf=base64.b64encode(pdf).decode() if pdf else None,
        remote=remote,
        save=save,
        index=index,
    )
    try:
        p = subprocess.run(
            [sys.executable, "-X", "faulthandler", str(ROOT / "isolated.py")],
            cwd=ROOT,
            input=json.dumps(req),
            capture_output=True,
            text=True,
            timeout=240,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            "The model timed out after four minutes. Try a smaller CSV."
        ) from e
    if p.returncode:
        print(
            f"IncomeIQ model process exited with {p.returncode}",
            p.stderr,
            file=sys.stderr,
            flush=True,
        )
        if "libomp.dylib" in p.stderr:
            raise RuntimeError(
                "Missing OpenMP runtime. On macOS, run brew install libomp and retry."
            )
        reason = (
            p.stderr.strip().splitlines()[-1][:250]
            if p.returncode > 0 and p.stderr.strip()
            else "Check the Terminal window for the native error."
        )
        raise RuntimeError(f"Model process exited with code {p.returncode}. {reason}")
    return json.loads(p.stdout)


if __name__ == "__main__":
    import contextlib

    req = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        from finance import read_csv
        from ml import explain

        data = base64.b64decode(req["csv"])
        if req["index"] is None:
            from workflow import run

            result = run(
                data,
                base64.b64decode(req["pdf"]) if req["pdf"] else None,
                req["remote"],
                ROOT / "runs.sqlite" if req["save"] else None,
            )
        else:
            result = explain(read_csv(data), req["index"])
    print(json.dumps(result))
