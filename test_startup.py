from pathlib import Path
from unittest.mock import patch
import subprocess
from streamlit.testing.v1 import AppTest
from isolated import invoke, ROOT
from samples import sample
import pytest


def test_worker_failure():
    with patch(
        "isolated.subprocess.run",
        return_value=subprocess.CompletedProcess([], -11, "", ""),
    ):
        with pytest.raises(RuntimeError, match="-11"):
            invoke(*sample(2))


def test_visible_failure():
    with patch("isolated.invoke", side_effect=RuntimeError("Model exited")):
        t = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        assert not t.exception and "Model exited" in t.error[0].value
        assert any("Saved demo only" in x.value for x in t.warning)
        assert t.session_state.result["status"] == "SUPPORTED"


def test_explanation():
    result = invoke(sample(2)[0], index=0)
    assert "margin" in result
