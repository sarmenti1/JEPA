
import math


class WarmupCosineSchedule(object):


    def __init__(
        self,
        optimizer,
        warmup_steps,
        start_lr,
        ref_lr,
        T_max,
        last_epoch=-1,
        final_lr=0.0,
        power=3.0,
    ):
        self.optimizer = optimizer
        self.start_lr = float(start_lr)
        self.ref_lr = float(ref_lr)
        self.final_lr = float(final_lr)
        self.warmup_steps = int(warmup_steps)
        self.T_max = int(T_max) - int(warmup_steps)
        self.power = float(power)
        self._step = 0
        self.last_epoch = last_epoch

    def step(self):
        self._step += 1

        # 1) warmup: linear
        if self._step <= self.warmup_steps:
            t = self._step / max(1, self.warmup_steps)
            lr = self.start_lr + t * (self.ref_lr - self.start_lr)

        # 2) decay: polynomial
        else:
            t = (self._step - self.warmup_steps) / max(1, self.T_max)
            t = min(max(t, 0.0), 1.0)

            decay = (1.0 - t) ** self.power
            lr = self.final_lr + (self.ref_lr - self.final_lr) * decay

        for group in self.optimizer.param_groups:
            group["lr"] = lr

        return lr


class CosineWDSchedule(object):
    """Polynomial decay for weight decay"""

    def __init__(self, optimizer, ref_wd, T_max, final_wd=0.0, power=3.0):
        self.optimizer = optimizer
        self.ref_wd = float(ref_wd)
        self.final_wd = float(final_wd)
        self.T_max = int(T_max)
        self.power = float(power)
        self._step = 0

    def step(self):
        self._step += 1
        t = min(self._step / max(1, self.T_max), 1.0)
        decay = (1.0 - t) ** self.power
        wd = self.final_wd + (self.ref_wd - self.final_wd) * decay

        for group in self.optimizer.param_groups:
            if not group.get("WD_exclude", False):
                group["weight_decay"] = wd

        return wd

