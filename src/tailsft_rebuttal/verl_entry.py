"""verl 0.6.1 driver. Keep the stock PPO loop, objective and validation schedule.

In this version fit() calls _save_checkpoint before it hands the completed update
to Tracking.log. Defer that save to the same update's flushed log boundary so a
published checkpoint cannot outlive its training reward. No patches in workers.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time

from . import children, h100_ops as ops, lease, reliability
from .resume import save_seconds, write_json


class StopAtBoundary(Exception):
    pass


class Boundary:
    def __init__(self, trainer, save):
        self.folder = Path(trainer.config.trainer.default_local_dir).parent
        self.total = trainer.total_training_steps
        self.every = trainer.config.trainer.save_freq
        self.save = save
        self.pending = False
        self.last = time.monotonic()
        self.cost = None

    def request(self):
        self.pending = True

    def logged(self, data, step):
        if "training/global_step" not in data:   # validation before training
            return
        lease.check()
        reward = float(data["critic/rewards/mean"])
        if data["training/global_step"] != step or not math.isfinite(reward):
            raise RuntimeError("invalid training reward or step")
        write_json(self.folder / "train-rewards" / f"{step}.json", {"step": step, "mean": reward})
        stop = children.should_stop(self.folder)
        if not stop and ops.remaining_seconds() == 0:
            children.stop_file(self.folder).write_text("deadline exceeded")
            stop = True
        scheduled = step == self.total or step % self.every == 0
        if not (self.pending or scheduled or stop or time.monotonic() - self.last >= save_seconds(cost=self.cost)):
            return
        ckpt = self.folder / "ckpt"
        if not scheduled:
            # Never select an emergency snapshot as a scientific evaluation point.
            write_json(ckpt / f"resume-only-{step}.json", {"step": step})
        lease.check()
        start = time.monotonic()
        self.save()
        self.last = time.monotonic()
        self.cost = self.last - start
        reliability.log_cost(self.folder, ckpt / f"global_step_{step}", self.cost)
        self.pending = False
        if step < self.total and (stop or children.should_stop(self.folder)):
            raise StopAtBoundary


def fit(trainer, tracking, original_fit):
    boundary = Boundary(trainer, trainer._save_checkpoint)
    logger = tracking.FileLogger

    class Flushed(logger):
        def log(self, data, step):
            super().log(data, step)
            self.fp.flush()
            os.fsync(self.fp.fileno())
            boundary.logged(data, step)

    tracking.FileLogger = Flushed
    trainer._save_checkpoint = boundary.request
    try:
        return original_fit()
    except StopAtBoundary:
        return None
    finally:
        tracking.FileLogger = logger
        trainer._save_checkpoint = boundary.save


def main():
    import hydra
    import ray
    from verl.trainer import main_ppo as ppo

    class Runner(ppo.TaskRunner):
        def run(self, config):
            from verl.trainer import main_ppo
            from verl.utils import tracking
            original = main_ppo.RayPPOTrainer

            class Trainer(original):
                def fit(self):
                    return fit(self, tracking, super().fit)

            main_ppo.RayPPOTrainer = Trainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original

    @hydra.main(config_path=str(Path(ppo.__file__).parent / "config"), config_name="ppo_trainer", version_base=None)
    def launch(config):
        ppo.run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(Runner))

    launch()


if __name__ == "__main__":
    main()
