#!/usr/bin/env python3
"""Patch PyTorch 2.14.1 torch/cuda/memory.py to avoid C++ _cuda_memorySnapshot refcount theft on mempool_id."""
from pathlib import Path
import re
import torch.cuda.memory as m

path = Path(m.__file__)
src = path.read_text(encoding="utf-8")

replacement = """def memory_snapshot(mempool_id=None, include_traces=True):
    # Workaround PyTorch 2.14.1 C++ refcount theft in _cuda_memorySnapshot(mempool_id):
    # passing non-immortal (>256) PyLong pool IDs steals a borrowed reference without Py_INCREF.
    segments = torch._C._cuda_memorySnapshot((0, 0, include_traces))["segments"]
    if mempool_id is None:
        return segments
    target = (int(mempool_id[0]), int(mempool_id[1]))
    return [seg for seg in segments if tuple(seg["segment_pool_id"]) == target]
"""

pattern = re.compile(
    r"^def memory_snapshot\(mempool_id=None,\s*include_traces=True\):.*?(?=^def |^class |\Z)",
    re.M | re.S,
)
if not pattern.search(src):
    raise RuntimeError(f"Could not locate memory_snapshot() in {path}")

patched = pattern.sub(replacement + "\n\n", src, count=1)
path.write_text(patched, encoding="utf-8")
print(f"Patched PyTorch memory_snapshot in {path}")
