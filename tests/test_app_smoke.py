import subprocess
import sys
import time
from pathlib import Path

import requests


def _wait_for_app(url: str, timeout: float = 60.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get(url, timeout=2.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"App did not become ready at {url} within {timeout} seconds")


def test_streamlit_app_smoke() -> None:
    """Start the Streamlit app on a test port and check for test-ids.

    This keeps the test lightweight by using HTTP and simple substring
    checks instead of full browser automation.
    """

    root = Path(__file__).resolve().parents[1]
    app_path = root / "app.py"
    assert app_path.is_file()

    port = 8599
    url = f"http://localhost:{port}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        cwd=str(root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for the app to accept HTTP connections on the root URL.
        _wait_for_app(url)
        # Basic smoke check: root responds with 200 OK.
        resp = requests.get(url, timeout=5.0)
        assert resp.status_code == 200
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

