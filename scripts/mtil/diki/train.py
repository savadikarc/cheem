import logging
import os
import time
from pathlib import Path
from collections import OrderedDict
from contextlib import suppress
from datetime import datetime
from functools import partial

import torch
import torch.nn as nn
import torchvision.utils
from torch.utils.data import DataLoader
import yaml
from torch.nn.parallel import DistributedDataParallel as NativeDDP
# << 
from torch.utils.data import RandomSampler
import torch.distributed as dist
#  >>

import numpy as np
import random

import hydra
from omegaconf import DictConfig, OmegaConf

import pandas as pd

from timm import utils
from timm.data import resolve_data_config
from timm.models import create_model, safe_model_name, model_parameters
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler_v2, scheduler_kwargs
from timm.utils.model import unwrap_model

from cheem.wrappers.simple_wrapper import DIKIWrapper, ClsHead
from cheem.trainers.prompt_trainer import DIKITrainer
from cheem.dist import DistConfig
from cheem.modules.diki import DIKIBlock

from cheem.logging import Logger
from cheem.datasets.mtil import MTIL

has_native_amp = False
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

try:
    import wandb
    has_wandb = True
except ImportError:
    has_wandb = False


_logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../../conf", config_name="config")
def main(cfg: DictConfig):

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print(OmegaConf.to_yaml(cfg))

    # Override the parameters
    img_size = cfg.training.img_size

    # Set up logging
    time_now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    log_dir = Path(cfg.output_dir, "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = str(Path(log_dir, "train.log"))

    # Save the configuration
    cfg_path = Path(log_dir, "train_args.yaml")
    with open(cfg_path, "w") as f:
        OmegaConf.save(cfg, f)

    logger = Logger(log_dir, logfile, cfg.log_wandb)

    # TODO: Distributed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_config = DistConfig(distributed=False, rank=0, local_rank=0, world_size=1, worker_id=0)

    if dist_config.is_primary() and cfg.log_wandb:
        run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_username, name=f"ewc")
        # run.config.update(_config.config_dict)

    utils.random_seed(cfg.seed, 0)

    # Task setup
    num_tasks = len(cfg.benchmark.task_order) - 1
    # num_tasks = 2

    backbone = create_model(
        cfg.model,
        pretrained=True,
        in_chans=3,
        num_classes=1000,
        drop_path_rate=cfg.training.drop_path,
        global_pool=None,
        scriptable=False,
        pretrained_strict=True,
        img_size=img_size,
        block_fn=DIKIBlock,
    )

    # create the train and eval datasets
    task_roots = {name: cfg.benchmark.task_config[name]['root'] for name in cfg.benchmark.task_order}
    data_root = os.path.join(cfg.root_dir, cfg.benchmark.root)
    cache_root = os.path.join(cfg.root_dir, cfg.benchmark.cache_root)
    mean = backbone.pretrained_cfg["mean"]
    std = backbone.pretrained_cfg["std"]
    _logger.info(f"mean: {mean}, std: {std}")
    dataset_train = MTIL(
        data_root, 
        cfg.benchmark.task_order, 
        task_roots, 
        split="train", 
        cache_dir=cache_root, 
        val_ratio=cfg.benchmark.val_ratio,
        offset_classes=True,
        mean=mean,
        std=std
    )
    dataset_eval = MTIL(
        data_root, 
        cfg.benchmark.task_order, 
        task_roots, 
        split=cfg.training.eval_split, 
        cache_dir=cache_root, 
        val_ratio=cfg.benchmark.val_ratio,
        offset_classes=True,
        mean=mean,
        std=std
    )

    def backbone_iterator(backbone):
        for l, block in enumerate(backbone.blocks):
            if l > cfg.training.n_prompt_layers:
                yield (f"block_{l}", block.attn)

    def head_factory(backbone):
        feature_dim = backbone.num_features

        heads = ClsHead()
        for idx in range(1, num_tasks+1):
            task_name = cfg.benchmark.task_order[idx]
            heads[str(idx)] = nn.Linear(feature_dim, cfg.benchmark.task_config[task_name]['num_classes'])

        return heads
    

    model = DIKIWrapper(
        backbone, 
        backbone_iterator=backbone_iterator, 
        head_factory=head_factory, 
        prompt_length=cfg.training.prompt_length, 
        num_tasks=num_tasks, 
        prompt_layers=list(range(cfg.training.n_prompt_layers, len(backbone.blocks)))
    )
    # move model to GPU, enable channels last layout if set
    model.to(device=device)

    _logger.info(f"{model}")

    # setup loss function
    train_loss_fn = nn.CrossEntropyLoss()
    train_loss_fn = train_loss_fn.to(device=device)

    trainer = DIKITrainer(
        cfg, 
        model, 
        None,
        None,
        train_loss_fn, 
        None,
        None,
        cfg.output_dir, 
        device=device,
        task_idx=None,
        logger=logger
    )
    
    trainer_checkpoint_dir = Path(cfg.output_dir, "checkpoints")
    trainer_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    agnostic_accuracies = np.zeros((num_tasks, num_tasks))
    local_accuracies = np.zeros((num_tasks, num_tasks))

    for task_idx in range(1, num_tasks+1):
        dataset_idx = task_idx - 1 # 0 is the task of the base model, so the dataset is not loaded
        dataset_train.load_task(dataset_idx)
        dataset_eval.load_task(dataset_idx)

        loader_train  = DataLoader(dataset_train, batch_size=cfg.training.batch_size, shuffle=True, drop_last=True, num_workers=cfg.training.workers)
        loader_eval = DataLoader(dataset_eval, batch_size=cfg.training.batch_size, shuffle=False, drop_last=False, num_workers=cfg.training.workers)

        if dist_config.is_primary():
            train_size = len(dataset_train)
            val_size = len(dataset_eval)
            _logger.info(f"Train Set Size: {train_size}, {cfg.training.eval_split} Set Size: {val_size}")

        trainer.set_task_idx(task_idx, train=True)
        trainer.update_loaders(loader_train, loader_eval)

        trainer.print_info()

        # Create a new optimizer for each task
        # so that the states are reset
        optimizer = create_optimizer_v2(
            model,
            **optimizer_kwargs(cfg=cfg.training.optim),
        )

        # setup learning rate schedule and starting epoch
        updates_per_epoch = len(loader_train)
        lr_scheduler, num_epochs = create_scheduler_v2(
            optimizer,
            **scheduler_kwargs(cfg.training.optim),
            updates_per_epoch=updates_per_epoch,
        )
        trainer.update_optimizer_and_scheduler(optimizer, lr_scheduler=lr_scheduler)
        
        trainer.train(cfg.training.epochs)

        # Evaluate
        for eval_task_idx in range(1, task_idx+1):
            trainer.set_task_idx(eval_task_idx)
            dataset_eval.load_task(eval_task_idx-1)
            loader_eval = DataLoader(dataset_eval, batch_size=cfg.training.batch_size, shuffle=False, drop_last=False, num_workers=cfg.training.workers)
            trainer.update_loaders(eval_loader=loader_eval)
            
            agnostic_metrics = trainer.evaluate_agnostic()
            agnostic_accuracies[eval_task_idx-1, task_idx-1] = agnostic_metrics["top1"]
            
            trainer.set_task_idx(eval_task_idx, train=False)
            local_metrics = trainer.evaluate()
            local_accuracies[eval_task_idx-1, task_idx-1] = local_metrics["top1"]

        _logger.info(f"Agnostic Accuracies: {agnostic_accuracies}")
        _logger.info(f"Local Accuracies: {local_accuracies}")

    # Convert accuracies nested list and save as yaml
    agnostic_accuracies = agnostic_accuracies.tolist()
    local_accuracies = local_accuracies.tolist()

    agnostic_acc_path = Path(cfg.output_dir, "agnostic_accuracies_temp.yaml")
    with open(agnostic_acc_path, "w") as f:
        yaml.dump(agnostic_accuracies, f)

    local_acc_path = Path(cfg.output_dir, "accuracies_temp.yaml")
    with open(local_acc_path, "w") as f:
        yaml.dump(local_accuracies, f)

    checkpoint_dir = Path(cfg.output_dir)
    # Remove all files ending with .pth.tar
    for f in checkpoint_dir.glob("*.pth.tar"):
        _logger.info(f"Removing {f}")
        f.unlink()


if __name__ == '__main__':
    main()
