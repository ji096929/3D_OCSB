"""Unified workspace path configuration (eliminates hardcoded server paths across modules)."""

import os
import sys


def get_base_dir() -> str:
    env = os.environ.get("WS_BASE_DIR", "").strip()
    if env:
        return env
    for cand in ("/6TB/jh/s3dis_local", "/data01/jh"):
        if os.path.isdir(cand):
            return cand
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def setup_sys_path() -> str:
    """Adds 3D_OCSB_v2 and GFS-VL/PLA to sys.path using WS_BASE_DIR."""
    base = get_base_dir()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        repo_root,
        os.path.join(base, "code", "3D_OCSB_v2"),
        os.path.join(base, "code", "GFS-VL"),
        os.path.join(base, "code", "GFS-VL", "pointcept", "models", "PLA"),
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    return base


def get_scannet_raw_root() -> str:
    """Resolves ScanNet-20 processed root (supports both jh170 ws_local and standard data dir)."""
    env = os.environ.get("SCANNET_RAW_ROOT", "").strip()
    if env and os.path.isdir(env):
        return env
    base = get_base_dir()
    for cand in (
        os.path.join(base, "data", "scannet200_gfs"),
        "/6TB/jh/ws_local/data/scannet200_gfs",
        "/data01/jh/data/scannet200_gfs",
    ):
        if os.path.isdir(cand) and os.path.isdir(os.path.join(cand, "train")):
            return cand
    return os.path.join(base, "data", "scannet200_gfs")
