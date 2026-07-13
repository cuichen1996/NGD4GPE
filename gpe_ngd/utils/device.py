"""Shared GPU device selection — pick the GPU with the most free VRAM."""
from __future__ import annotations

import torch


def pick_device() -> torch.device:
    """Return a ``torch.device`` backed by the GPU with the most free memory.

    On single-GPU systems (or when CUDA is unavailable) the behaviour is
    identical to ``torch.device("cuda:0")`` / ``torch.device("cpu")``.
    On multi-GPU systems every device is queried via
    :func:`torch.cuda.mem_get_info` and the one with the largest free
    block is selected.  A loguru info message is emitted so the choice
    is visible in the training log.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")

    n_gpus = torch.cuda.device_count()
    if n_gpus == 1:
        return torch.device("cuda:0")

    free_mem = [torch.cuda.mem_get_info(i)[0] for i in range(n_gpus)]
    best = int(max(range(n_gpus), key=lambda i: free_mem[i]))

    try:
        from loguru import logger as _log
        _log.info(
            f"Selected GPU {best} ({torch.cuda.get_device_name(best)}) "
            f"--- free VRAM: {free_mem[best] / 2**30:.2f} GB "
            f"(out of {n_gpus} GPUs)"
        )
    except ImportError:
        pass

    return torch.device(f"cuda:{best}")
