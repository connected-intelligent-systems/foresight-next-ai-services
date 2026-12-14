#!/usr/bin/env python3
"""Exercise the local CPU images using the bundled requests, without host ports."""
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
VERSION = (ROOT / "VERSION").read_text().strip()
CLIENT = """
import sys
import urllib.request
req = urllib.request.Request("http://127.0.0.1:8000/" + sys.argv[1],
    data=sys.stdin.buffer.read(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as response:
    sys.stdout.buffer.write(response.read())
"""


def docker(*args, data=None):
    return subprocess.check_output(["docker", *args], input=data).decode().strip()


def check(name, endpoint, sample, *options):
    ref = f"localhost/foresight-next-ai-services/{name}:{VERSION}"
    container = docker("run", "-d", "--pull=never", "--network=none", *options, ref)
    try:
        for _ in range(90):
            state = json.loads(docker("inspect", "-f", "{{json .State}}", container))
            if not state["Running"] or state["Health"]["Status"] == "unhealthy":
                raise RuntimeError(f"{name} failed to start")
            if state["Health"]["Status"] == "healthy":
                break
            time.sleep(2)
        else:
            raise TimeoutError(name)
        result = json.loads(docker("exec", "-i", container, "python3", "-c", CLIENT,
                                   endpoint, data=(ROOT / name / sample).read_bytes()))
        if name == "load-forecasting":
            quantiles = result["quantiles"]
            if len(quantiles) != 9 or any(len(q) != 24 for q in quantiles.values()):
                raise ValueError("Expected 9 quantiles for 24 hours")
        elif name == "nilm":
            if not result or not all({"time", "value"} <= row.keys() for row in result):
                raise ValueError("Expected a time series")
        elif not {"confid_asleep", "confid_recent_wu", "confid_awake", "wu_time"} <= result.keys():
            raise ValueError("Expected wake-up confidences and time")
        print(f"{name} /health and /{endpoint} passed", flush=True)
    except Exception:
        subprocess.run(["docker", "logs", "--tail", "40", container], check=False)
        raise
    finally:
        docker("rm", "-f", container)


if __name__ == "__main__":
    check("load-forecasting", "forecast", "sample_data/example_request.json")
    check("wakeup-detection", "estimate", "res/sample_request.json")
    nilm = ROOT / "nilm"
    weights = ("models/5_Dishwasher/best_acc_model.pth", "scalers/SM.pkl", "scalers/DW.pkl")
    missing = [path for path in weights if not (nilm / path).is_file()]
    if missing:
        print(f"nilm skipped, missing model weights in nilm/: {', '.join(missing)}. "
              "See nilm/README.md", flush=True)
    else:
        check("nilm", "predict", "input.json", "-e", "APPLIANCE=DW", "-e", "hid=5",
              "-v", f"{nilm / 'models'}:/app/models:ro",
              "-v", f"{nilm / 'scalers'}:/app/scalers:ro")
