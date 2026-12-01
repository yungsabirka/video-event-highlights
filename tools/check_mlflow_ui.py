"""Bounded localhost-only UI acceptance check; stop the process tree afterwards."""

import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from video_event_highlights.data.protocol import write_json
from video_event_highlights.training.tracking import ui_command


def main():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    folder = root / ".cache/mlflow-ui-check"
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MLFLOW_DISABLE_TELEMETRY="true", TEMP=str(folder), TMP=str(folder))
    report = {"ok": False, "host": "127.0.0.1", "temporary_port": port}
    with (folder / "server.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(ui_command(root / "runs/mlflow", port), cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(folder / "process.json", {"pid": proc.pid, "port": port})
        try:
            deadline = time.monotonic() + 45
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("MLflow server exited before readiness; see .cache/mlflow-ui-check/server.log")
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        health = response.status
                    with opener.open(f"http://127.0.0.1:{port}/", timeout=2) as response:
                        ui = response.status
                    report.update(ok=health == ui == 200, health_status=health, ui_status=ui)
                    break
                except OSError:
                    time.sleep(0.5)
            if not report["ok"]:
                raise RuntimeError("MLflow UI did not become ready within 45 seconds")
        finally:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=10)
            else:
                proc.terminate()
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            report["server_stopped"] = proc.poll() is not None
            write_json(root / "docs/checks/mlflow-ui.windows.json", report)
    print(report)


if __name__ == "__main__":
    main()
