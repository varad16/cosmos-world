#!/usr/bin/env python3
"""Phase 3 readiness check. Reports what is and isn't set up for a real run.

Usage:  python scripts/phase3_smoke.py --config config.cosmos.json

Checks (none of these are fatal — it just prints a checklist):
  * GPU / torch availability
  * Cosmos Predict repo + inference script present
  * Cosmos Reason NIM endpoint reachable
  * OpenCLIP (controllability probe) importable
  * NeuroNCAP repo present
"""
import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cacd.realconfig import RealConfig  # noqa: E402


def ok(b):  # checkmark / cross without unicode noise
    return "[ ok ]" if b else "[ -- ]"


def check_torch_gpu():
    try:
        import torch
        return True, f"torch {torch.__version__}, cuda={torch.cuda.is_available()}, " \
                     f"devices={torch.cuda.device_count() if torch.cuda.is_available() else 0}"
    except Exception as e:
        return False, f"torch not importable ({e})"


def check_predict(rc):
    p = os.path.join(rc.predict.repo_path, rc.predict.inference_script)
    return os.path.exists(p), p


def check_reason(rc):
    url = rc.reason.base_url.rstrip("/") + "/models"
    try:
        urllib.request.urlopen(url, timeout=5)
        return True, url
    except Exception as e:
        return False, f"{url} ({e})"


def check_clip():
    try:
        import open_clip  # noqa: F401
        return True, "open_clip importable"
    except Exception as e:
        return False, f"open_clip not importable ({e})"


def check_neuroncap(rc):
    return os.path.isdir(rc.neuroncap.repo_path), rc.neuroncap.repo_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.cosmos.json")
    args = ap.parse_args()

    real = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            real = json.load(f).get("real", {})
    rc = RealConfig.from_dict(real)

    print(f"\nPhase 3 readiness (config: {args.config})")
    print("-" * 60)
    for label, (good, detail) in [
        ("GPU / torch", check_torch_gpu()),
        ("Cosmos Predict repo", check_predict(rc)),
        ("Cosmos Reason endpoint", check_reason(rc)),
        ("OpenCLIP probe", check_clip()),
        ("NeuroNCAP repo", check_neuroncap(rc)),
    ]:
        print(f"{ok(good)} {label:<24} {detail}")
    print("-" * 60)
    print("Anything marked [ -- ] must be installed/configured before a real run.")
    print("The mock backend (backend='mock') runs regardless of the above.\n")


if __name__ == "__main__":
    main()
