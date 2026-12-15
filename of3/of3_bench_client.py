import argparse
import gc
import json
import resource
import time

import pytorch_lightning as pl
import torch

import nvflare.client.lightning as flare
from openfold3.core.config import config_utils
from openfold3.entry_points.experiment_runner import TrainingExperimentRunner
from openfold3.entry_points.validator import TrainingExperimentConfig


def _to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


class OF3Probe(pl.Callback):
    def __init__(self, n, out_dir, site, mode, gpu):
        self.t0 = time.monotonic()
        self.n = n
        self.out_dir = out_dir
        self.site = site
        self.mode = mode
        self.gpu = gpu
        self.fits = 0
        self.loader_times = []
        self.train_step_s = []
        self.val_s = []
        self._loader_start = None
        self._awaiting_first_batch = False
        self._step_start = None
        self._val_start = None

    def on_train_start(self, trainer, pl_module):
        self.fits += 1

    def on_train_epoch_start(self, trainer, pl_module):
        self._loader_start = time.monotonic()
        self._awaiting_first_batch = True

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        now = time.monotonic()
        if self._awaiting_first_batch and self._loader_start is not None:
            self.loader_times.append(now - self._loader_start)
            self._awaiting_first_batch = False
        self._step_start = now

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.gpu:
            torch.cuda.synchronize()
        self.train_step_s.append(time.monotonic() - self._step_start)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_start = time.monotonic()

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.gpu:
            torch.cuda.synchronize()
        if self._val_start is not None:
            self.val_s.append(time.monotonic() - self._val_start)
        self.dump()

    def dump(self):
        wall_s = time.monotonic() - self.t0
        rounds_done = max(1, len(self.val_s))
        json.dump(
            {
                'site': self.site,
                'mode': self.mode,
                'wall_s': wall_s,
                'per_round_s': wall_s / rounds_done,
                'fits': self.fits,
                'loader_times': self.loader_times,
                'train_step_s': self.train_step_s,
                'val_s': self.val_s,
                'val_per_round_s': sum(self.val_s) / len(self.val_s) if self.val_s else 0.0,
                'max_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                'gpu_max_alloc_mb': torch.cuda.max_memory_allocated() / (2**20) if self.gpu else 0.0,
            },
            open(f'{self.out_dir}/{self.site}.json', 'w'),
            indent=1,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['A', 'B'], required=True)
    p.add_argument('--runner-yaml', required=True)
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--precision', default='bf16-mixed')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    flare.init()
    site = flare.get_site_name()
    gpu = torch.cuda.is_available()
    pl.seed_everything(int(site.rsplit('-', 1)[-1]))

    runner_dict = config_utils.load_yaml(args.runner_yaml)
    runner_dict['experiment_settings']['output_dir'] = f'{args.out}/{site}_of3'
    runner_dict['data_module_args']['num_workers'] = args.workers
    runner_dict['data_module_args']['num_workers_validation'] = min(args.workers, 4)
    runner_dict['data_module_args']['persistent_workers'] = False
    runner_dict['data_module_args']['epoch_len'] = args.n if args.mode == 'A' else args.n * args.rounds
    runner_dict['pl_trainer_args']['precision'] = args.precision
    runner_dict['pl_trainer_args']['devices'] = 1
    runner_dict['pl_trainer_args']['num_nodes'] = 1
    runner_dict['pl_trainer_args']['num_sanity_val_steps'] = 0

    expt_config = TrainingExperimentConfig.model_validate(runner_dict)
    expt_runner = TrainingExperimentRunner(expt_config)
    expt_runner.setup()

    model = expt_runner.lightning_module
    model.transfer_batch_to_device = lambda batch, device, dataloader_idx: _to_device(batch, device)

    probe = OF3Probe(args.n, args.out, site, args.mode, gpu)
    common = dict(
        accelerator='auto',
        devices=1,
        precision=args.precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[probe],
    )

    if args.mode == 'B':
        trainer = pl.Trainer(max_epochs=1, val_check_interval=args.n, **common)
        flare.patch(trainer, sync_every_n_steps=args.n)
        trainer.fit(model, datamodule=expt_runner.lightning_data_module)
    else:
        trainer = pl.Trainer(max_steps=args.n, **common)
        flare.patch(trainer)
        while flare.is_running():
            if flare.receive() is None:
                break
            trainer.fit(model, datamodule=expt_runner.lightning_data_module)
            gc.collect()

    probe.dump()
    print(f'[{site}] of3 bench done: script reached its end', flush=True)


if __name__ == '__main__':
    main()
