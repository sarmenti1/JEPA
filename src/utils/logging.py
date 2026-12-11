# src/utils/logging.py

import csv
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Tuple, Any

import torch


def gpu_timer(closure: Callable[[], Any], log_timings: bool = True) -> Tuple[Any, float]:

    use_cuda_events = bool(log_timings) and torch.cuda.is_available()

    if use_cuda_events:
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        result = closure()
        end_evt.record()
        torch.cuda.synchronize()
        elapsed_ms = float(start_evt.elapsed_time(end_evt))
        return result, elapsed_ms

    # CPU fallback（仍给毫秒）
    t0 = time.perf_counter()
    result = closure()
    t1 = time.perf_counter()
    elapsed_ms = (t1 - t0) * 1000.0 if log_timings else -1.0
    return result, float(elapsed_ms)


class CSVLogger:

    def __init__(self, fname: str, *argv, mode: str = "a"):
        self.fname = fname
        if mode not in {"a", "w"}:
            raise ValueError("CSVLogger mode must be 'a' or 'w'")
        self.types = []
        self.headers = []

        for spec in argv:
            if not (isinstance(spec, (list, tuple)) and len(spec) == 2):
                raise ValueError("each column spec must be (fmt, header)")
            fmt, header = spec
            self.types.append(fmt)
            self.headers.append(header)


        with open(self.fname, mode=mode, newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.headers)

    def log(self, *argv):
        if len(argv) != len(self.types):
            raise ValueError(f"expected {len(self.types)} values, got {len(argv)}")

        row = []
        for fmt, val in zip(self.types, argv):

            row.append(fmt % val)
        with open(self.fname, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(row)


@dataclass
class _AvgState:
    val: float = 0.0
    avg: float = 0.0
    max: float = float("-inf")
    min: float = float("inf")
    sum: float = 0.0
    count: int = 0


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self._s = _AvgState()

    @property
    def val(self):
        return self._s.val

    @property
    def avg(self):
        return self._s.avg

    @property
    def max(self):
        return self._s.max

    @property
    def min(self):
        return self._s.min

    @property
    def sum(self):
        return self._s.sum

    @property
    def count(self):
        return self._s.count

    def update(self, val, n: int = 1):
        s = self._s
        s.val = val
        try:
            s.max = max(s.max, val)
            s.min = min(s.min, val)
        except Exception:
            # 保持旧实现的“异常忽略”
            pass
        s.sum += float(val) * int(n)
        s.count += int(n)
        s.avg = s.sum / max(1, s.count)


def grad_logger(named_params: Iterable[Tuple[str, torch.nn.Parameter]]) -> AverageMeter:

    stats = AverageMeter()
    stats.first_layer = None
    stats.last_layer = None
    stats.first_ca_layer = None
    stats.last_ca_layer = None

    for name, p in named_params:
        if p is None or p.grad is None:
            continue
        if name.endswith(".bias") or (hasattr(p, "shape") and len(p.shape) == 1):
            continue


        g = p.grad.detach()
        gn = float(torch.linalg.vector_norm(g).item())
        stats.update(gn)

        if "qkv" in name or name.endswith("attn.in_proj_weight"):
            stats.last_layer = gn
            if stats.first_layer is None:
                stats.first_layer = gn

        if "cross_attention" in name:
            stats.last_ca_layer = gn
            if stats.first_ca_layer is None:
                stats.first_ca_layer = gn

    if stats.first_layer is None or stats.last_layer is None:
        stats.first_layer = 0.0
        stats.last_layer = 0.0
    if stats.first_ca_layer is None or stats.last_ca_layer is None:
        stats.first_ca_layer = 0.0
        stats.last_ca_layer = 0.0

    return stats
