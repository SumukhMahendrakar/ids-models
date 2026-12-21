"""Start the platform and open it in the browser (used by run.bat / run.sh).

    python backend/serve.py [--port 8000] [--no-browser]

If the platform is already running on the port, the browser is simply opened there. If another program holds the port,
the next free port (up to +10) is used. Everything runs locally; no internet connection is needed after setup.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)


def ours(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return json.load(r).get("status") == "ok"
    except Exception:
        return False


def free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def open_when_ready(url: str, port: int) -> None:
    for _ in range(240):
        if ours(port):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.getenv("IDS_PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    port = a.port
    if ours(port):
        print(f"The platform is already running: http://127.0.0.1:{port}")
        if not a.no_browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        return
    while not free(port) and port < a.port + 10:
        port += 1
    if not free(port):
        sys.exit(f"Ports {a.port}-{port} are all in use. Pass a free one with --port.")
    if not (HERE.parent / "frontend" / "dist" / "index.html").exists():
        print("Note: frontend/dist is missing, so only the API will be served (build it with 'npm run build' in frontend/).")

    url = f"http://127.0.0.1:{port}"
    print(f"\n  IDS Research Platform  ->  {url}\n  (press Ctrl+C to stop)\n")
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(url, port), daemon=True).start()
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
