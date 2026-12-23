"""Check the local server and actual dropdown bundle before announcing the URL."""

import socket, subprocess, sys, time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
from urllib.parse import urljoin
import streamlit
from importlib.metadata import version


def main():
    assets = Path(streamlit.__file__).parent / "static"
    chunks = list((assets / "static" / "js").glob("Selectbox*.js"))
    if not chunks:
        chunks = list(assets.rglob("Selectbox*.js"))
    if not chunks:
        sys.exit(
            "Missing Selectbox files. Run .venv312/bin/python -m pip install --force-reinstall --no-deps streamlit=="
            + version("streamlit")
        )
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 8512))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    local = build_opener(ProxyHandler({}))
    p = subprocess.Popen(
        [
            sys.executable,
            "-X",
            "faulthandler",
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.address=127.0.0.1",
            "--server.fileWatcherType=none",
            "--server.port=" + str(port),
            "--server.headless=true",
        ]
    )
    try:
        for _ in range(100):
            if p.poll() is not None:
                sys.exit("Streamlit stopped during startup. Check the error above.")
            try:
                with local.open(url + "_stcore/health", timeout=2) as r:
                    if r.read().strip() == b"ok":
                        break
            except OSError:
                pass
            time.sleep(0.25)
        else:
            sys.exit(
                "No local health response after startup. Check Terminal for errors."
            )
        for chunk in chunks:
            with local.open(
                urljoin(url, chunk.relative_to(assets).as_posix()), timeout=5
            ) as r:
                if r.read() != chunk.read_bytes():
                    sys.exit("Local Selectbox JavaScript file mismatch.")
        print(
            f"\nREADY  {url}    Local health and Selectbox JavaScript verified.\nKeep this Terminal open. Press Control+C to stop.",
            flush=True,
        )
        rc = p.wait()
        if rc:
            sys.exit(
                f"Streamlit exited with status {rc}. Check the Terminal error above."
            )
    except KeyboardInterrupt:
        pass
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()


if __name__ == "__main__":
    main()
