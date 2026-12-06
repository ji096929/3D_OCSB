"""Unified experiment naming, meta.json writer, and structured metrics.jsonl logger."""

import os
import json
import time
import subprocess
import torch


def get_git_sha(repo_dir: str = "") -> str:
    try:
        d = repo_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        return subprocess.check_output(["git", "-C", d, "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def get_gpu_name(device: torch.device) -> str:
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(device)
    except Exception:
        pass
    return str(device)


def write_exp_meta(out_dir: str, title: str, purpose: str, changes: list):
    """Writes meta.json into an experiment batch folder for automatic dashboard display."""
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    tmp_path = f"{meta_path}.{os.getpid()}.tmp"
    payload = {
        "title": title,
        "purpose": purpose,
        "changes": list(changes),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, meta_path)


class MetricsLogger:
    """Appends lightweight per-interval training metrics to <out_json_prefix>.metrics.jsonl."""

    def __init__(self, out_json: str):
        base = out_json[:-5] if out_json.endswith(".json") else out_json
        self.path = base + ".metrics.jsonl"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        # Truncate any stale file from an aborted earlier run with the exact same name
        with open(self.path, "w", encoding="utf-8"):
            pass

    def log(self, record: dict):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
