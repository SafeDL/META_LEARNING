"""Colab 远程 GPU 与 Google Drive 挂载冒烟验证脚本（META_LEARNING 隔离目录）。

在浏览器 Colab 或 VS Code Google.colab 扩展中先挂载 Google Drive：
    from google.colab import drive
    drive.mount("/content/drive")
然后直接运行本脚本，或在单元中执行：
    !python colab_smoke_test.py

默认目录为 /content/drive/MyDrive/meta-learning-av-testing，实验名默认 rmt-win-smoke。
可通过环境变量 COLAB_DRIVE_ROOT、COLAB_EXP_NAME 或 COLAB_SMOKE_LOCAL_OUT 覆盖输出位置。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import socket
import sys
from pathlib import Path

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/meta-learning-av-testing"
DEFAULT_EXP_NAME = "rmt-win-smoke"
EXP_PREFIX = "rmt-win-"
BLOCKED_PROJECT_TOKEN = "av-causal-risk"
REQUIRED_SUBDIRS = ("checkpoints", "datasets", "logs", "metrics")


def validate_isolation(drive_root: str, exp_name: str) -> None:
    """校验 Drive 根目录与实验名满足本项目隔离约定。"""
    if BLOCKED_PROJECT_TOKEN in drive_root:
        raise ValueError(
            f"安全拦截：Drive 根目录包含其他项目标识 '{BLOCKED_PROJECT_TOKEN}': {drive_root}"
        )
    if not exp_name.startswith(EXP_PREFIX):
        raise ValueError(f"实验名必须以 '{EXP_PREFIX}' 开头，当前值: {exp_name}")
    if any(token in exp_name for token in ("/", "\\", "..")):
        raise ValueError(f"实验名不允许包含路径分隔符或 '..': {exp_name}")


def inspect_runtime() -> dict[str, object]:
    """收集 Python、CPU 及可选 PyTorch/CUDA 设备信息。"""
    info: dict[str, object] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "torch_available": False,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_gb": None,
    }
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return info

    info["torch_available"] = True
    info["torch_version"] = torch.__version__
    cuda_ok = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_ok
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def write_smoke_receipt(output_root: Path, exp_name: str, payload: dict[str, object]) -> Path:
    """确保标准子目录存在，并写入且回读校验轻量 JSON 回执。"""
    for subdir in REQUIRED_SUBDIRS:
        (output_root / subdir).mkdir(parents=True, exist_ok=True)

    receipt_path = output_root / "logs" / exp_name / "smoke_result.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    readback = json.loads(receipt_path.read_text(encoding="utf-8"))
    if readback.get("exp_name") != exp_name:
        raise RuntimeError(f"冒烟回执回读校验失败: {receipt_path}")
    return receipt_path


def main() -> int:
    drive_root = os.environ.get("COLAB_DRIVE_ROOT", DEFAULT_DRIVE_ROOT)
    exp_name = os.environ.get("COLAB_EXP_NAME", DEFAULT_EXP_NAME)
    local_out_override = os.environ.get("COLAB_SMOKE_LOCAL_OUT", "").strip()

    validate_isolation(drive_root, exp_name)
    runtime = inspect_runtime()
    payload: dict[str, object] = {
        "exp_name": exp_name,
        "drive_root": drive_root,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime": runtime,
    }

    print(f"[INFO] exp_name   = {exp_name}")
    print(f"[INFO] drive_root = {drive_root}")
    print(f"[INFO] python     = {runtime['python_version']}")
    if runtime["torch_available"]:
        print(
            f"[INFO] torch      = {runtime['torch_version']} | "
            f"cuda = {runtime['cuda_available']} | gpu = {runtime['gpu_name']}"
        )
    else:
        print("[INFO] torch      = 未安装（当前环境仅完成基础 Python 检查）")

    if local_out_override:
        receipt = write_smoke_receipt(Path(local_out_override), exp_name, payload)
        print(f"[OK]   已写入本地测试回执: {receipt}")
        return 0

    drive_mount = Path("/content/drive/MyDrive")
    if not drive_mount.exists():
        print(
            "[WARN] 未检测到 /content/drive/MyDrive。"
            "若在 Colab 中运行，请先执行 drive.mount('/content/drive')；"
            "若在本地验证，可设置 COLAB_SMOKE_LOCAL_OUT 指向临时目录。"
        )
        return 0

    receipt = write_smoke_receipt(Path(drive_root), exp_name, payload)
    print(f"[OK]   Drive 挂载与写入校验通过: {receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
