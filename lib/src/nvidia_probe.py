"""Small, dependency-free NVIDIA hardware and driver probe."""

import os
import re
import shutil
import subprocess
from typing import Callable, Optional


GPU_LISTING = re.compile(r"(?m)^GPU\s+\d+:", re.IGNORECASE)


def responding_gpu_listing(
        runner: Callable = subprocess.run,
        which: Callable[[str], Optional[str]] = shutil.which) -> Optional[str]:
    """Return ``nvidia-smi -L`` output only when hardware and driver respond."""
    try:
        pci = runner(
            ["lspci"], capture_output=True, check=False, timeout=2,
            text=True,
        )
        if pci.returncode == 0 and "nvidia" not in (pci.stdout or "").lower():
            return None
    except (OSError, subprocess.SubprocessError):
        # lspci is an optimization against false positives, not a requirement.
        pass

    if not which("nvidia-smi"):
        return None
    try:
        result = runner(
            ["nvidia-smi", "-L"], capture_output=True, check=False,
            timeout=2, text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (result.stdout or "").strip()
    if result.returncode != 0 or not GPU_LISTING.search(output):
        return None
    return output


def gpu_memory_bytes(
        runner: Callable = subprocess.run,
        which: Callable[[str], Optional[str]] = shutil.which,
        visible: Optional[str] = None) -> int:
    """Total memory in bytes of the smallest GPU CUDA may use; 0 when none responds."""
    if responding_gpu_listing(runner=runner, which=which) is None:
        return 0
    if visible is None:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    try:
        result = runner(
            ["nvidia-smi", "--query-gpu=uuid,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, check=False, timeout=2, text=True,
        )
        gpus = [(uuid.strip(), int(float(mib)) * 1024 ** 2)  # reported in MiB
                for uuid, mib in (line.split(',') for line in (result.stdout or '').splitlines() if line.strip())]
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0
    if visible is not None:
        wanted = [entry.strip() for entry in visible.split(',') if entry.strip()]
        if not wanted or wanted[0] == '-1':
            return 0
        # Plain indices follow CUDA's device order, not nvidia-smi's: only UUIDs map exactly.
        if all(entry.startswith(('GPU-', 'MIG-')) for entry in wanted):
            gpus = [gpu for gpu in gpus if any(gpu[0].startswith(entry) for entry in wanted)]
    return min((size for _, size in gpus), default=0)
