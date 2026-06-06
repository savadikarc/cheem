import argparse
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

from timm import utils
from timm.models import create_model
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler_v2, scheduler_kwargs
from timm.utils.model import unwrap_model

from cheem.utils.mean_functions import vit_cls_token_mean

from cheem.wrappers import Supernet, SimilaritySupernet
from cheem.modules.blocks import CHEEM_BLOCKS, CHEEM_ITERATORS
from cheem.trainers.cheem_trainer import SupernetTrainer
from cheem.dist import DistConfig
from cheem.sampling import Sampler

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


def get_model(task_idx, backbone, cfg: DictConfig, config_dir, dist_config):

    if task_idx > 1:
        arch_config_path = Path(config_dir, f"task_{task_idx-1}.yaml")
        with open(arch_config_path, "r") as f:
            arch_config = yaml.safe_load(f)
    else:
        arch_config = {}

    def head_factory(backbone):

        feature_dim = backbone.num_features

        heads = nn.ModuleDict()
        for idx in range(1, task_idx+1):
            task_name = cfg.benchmark.task_order[idx]
            heads[str(idx)] = nn.Linear(feature_dim, cfg.benchmark.task_config[task_name]['num_classes'])

        return heads
    
    backbone_iter_func = CHEEM_ITERATORS[cfg.training.cheem_component]
    mean_func = vit_cls_token_mean
    stat_funcs = {cfg.training.mean_key: mean_func} if cfg.training.explore_probability < 1. else None

    primitive_op_kwargs = OmegaConf.to_container(cfg.training.primitive_op_kwargs)
    if cfg.training.explore_probability < 1.:
        # Check if prompts per task are added
        model_class = SimilaritySupernet
        model = model_class(
            task_idx, 
            primitive_op_kwargs,
            backbone, 
            arch_config, 
            backbone_iter_func, 
            head_factory, 
            stat_funcs=stat_funcs, 
            similarity_stat=cfg.training.mean_key,
        )
    else:
        model = Supernet(task_idx, backbone, arch_config, iter_func, head_factory, op_factory, stat_funcs=stat_funcs, **cfg.training.op_factory_params)

    sampler_type = "hierarchical" if cfg.training.explore_probability < 1. else "uniform"
    sampler = Sampler(model, sampler_type, dist_config)

    return model, sampler


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    task_idx = cfg.task_idx
    task_name = cfg.benchmark.task_order[task_idx]

    assert task_idx > 0, "ImageNet is considerd the 0th task and handled separately."

    # Override the parameters
    img_size = cfg.training.img_size
    num_classes = cfg.benchmark.task_config.imagenet.num_classes

    # Set up logging
    time_now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    log_dir = Path(cfg.output_dir, "logs", f"{task_idx}-{task_name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = str(Path(log_dir, "search.log"))
    config_dir = Path(cfg.output_dir, "configs")

    # Save the configuration
    cfg_path = Path(log_dir, "search_args.yaml")
    with open(cfg_path, "w") as f:
        OmegaConf.save(cfg, f)

    logger = Logger(log_dir, logfile, cfg.log_wandb)

    _logger.info(f"{OmegaConf.to_yaml(cfg)}")

    # TODO: Distributed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dist_config = DistConfig(distributed=False, rank=0, local_rank=0, world_size=1, worker_id=0)

    # device = utils.init_distributed_device(args)
    # if args.distributed:
    #     _logger.info(
    #         'Training in distributed mode with multiple processes, 1 device per process.'
    #         f'Process {args.rank}, total {args.world_size}, device {args.device}.')
    # else:
    #     _logger.info(f'Training with a single process on 1 device ({args.device}).')
    # assert args.rank >= 0

    if dist_config.is_primary() and cfg.log_wandb:
        run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_username, group=cfg.exp_name, name=f"{task_name}_search")
        # Update the config from cfg
        run.config.update(OmegaConf.to_container(cfg))

    utils.random_seed(cfg.seed, 0)

    pretrained_strict = not cfg.training.cheem_component in ["query", "key", "value"]

    backbone = create_model(
        cfg.model,
        pretrained=True,
        in_chans=3,
        num_classes=num_classes,
        drop_path_rate=cfg.training.drop_path,
        global_pool=None,
        scriptable=False,
        block_fn=CHEEM_BLOCKS[cfg.training.cheem_component],
        pretrained_strict=pretrained_strict,
        img_size=img_size,
    )

    backbone.requires_grad_(False)

    model, sampler = get_model(task_idx, backbone, cfg, config_dir, dist_config)

    # Load the previous checkpoint
    _logger.info(f"Loading checkpoint from {cfg.checkpoint}")
    experts_state_dict = torch.load(cfg.checkpoint, map_location="cpu")

    model.load_state_dict(experts_state_dict)

    # move model to GPU, enable channels last layout if set
    model.to(device=device)

    _logger.info(f"{model}")

    optimizer = create_optimizer_v2(
        model,
        **optimizer_kwargs(cfg=cfg.training.optim),
    )

    # TODO: setup distributed training
    # if args.distributed:
    #     if utils.is_primary(args):
    #         _logger.info("Using native Torch DistributedDataParallel.")
    #     model = NativeDDP(model, device_ids=[device], broadcast_buffers=not args.no_ddp_bb, find_unused_parameters=True)

    # create the train and eval datasets
    task_roots = {name: cfg.benchmark.task_config[name]['root'] for name in cfg.benchmark.task_order}
    data_root = os.path.join(cfg.root_dir, cfg.benchmark.root)
    cache_root = os.path.join(cfg.root_dir, cfg.benchmark.cache_root)
    mean = backbone.pretrained_cfg["mean"]
    std = backbone.pretrained_cfg["std"]
    _logger.info(f"mean: {mean}, std: {std}")
    dataset_train = MTIL(data_root, cfg.benchmark.task_order, task_roots, split="train", cache_dir=cache_root, val_ratio=cfg.benchmark.val_ratio, mean=mean, std=std)
    dataset_val = MTIL(data_root, cfg.benchmark.task_order, task_roots, split="val", cache_dir=cache_root, val_ratio=cfg.benchmark.val_ratio, mean=mean, std=std)

    dataset_idx = 0 if cfg.load_single_task else task_idx - 1
    dataset_train.load_task(dataset_idx)
    dataset_val.load_task(dataset_idx)

    # TODO: distributed
    loader_train  = DataLoader(dataset_train, batch_size=cfg.training.batch_size, shuffle=True, drop_last=True, num_workers=cfg.training.workers)
    loader_val = DataLoader(dataset_val, batch_size=cfg.training.batch_size, shuffle=False, drop_last=False, num_workers=cfg.training.workers)

    if dist_config.is_primary():
        train_size = len(dataset_train)
        val_size = len(dataset_val)
        _logger.info(f"Train Set Size: {train_size}, Val Set Size: {val_size}")

    # setup loss function
    
    train_loss_fn = nn.CrossEntropyLoss()
    train_loss_fn = train_loss_fn.to(device=device)
    validate_loss_fn = nn.CrossEntropyLoss().to(device=device)

    # setup learning rate schedule and starting epoch
    updates_per_epoch = len(loader_train)
    lr_scheduler, num_epochs = create_scheduler_v2(
        optimizer,
        **scheduler_kwargs(cfg.training.optim),
        updates_per_epoch=updates_per_epoch,
    )

    trainer = SupernetTrainer(
        cfg, 
        model, 
        sampler,
        loader_train, 
        loader_val, 
        train_loss_fn, 
        optimizer, 
        lr_scheduler, 
        cfg.output_dir, 
        device=device,
        task_idx=task_idx,
        logger=logger
    )
    trainer.print_model_stats()
    trainer.train(cfg.training.epochs)

    if dist_config.is_primary():
        # Remove the checkpoints
        checkpoint_dir = Path(cfg.output_dir)
        checkpoint_files = checkpoint_dir.glob("*.pth.tar")
        for checkpoint_file in checkpoint_files:
            _logger.info(f"Removing file {checkpoint_file}")
            checkpoint_file.unlink()

        # Save a temp checkpoint
        checkpoint_dir = Path(cfg.output_dir, "temp_checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Remove the previous checkpoints
        checkpoint_files = checkpoint_dir.glob("*.pth.tar")
        for checkpoint_file in checkpoint_files:
            _logger.info(f"Removing file {checkpoint_file}")
            checkpoint_file.unlink()
        checkpoint_path = Path(checkpoint_dir, f"checkpoint_task_{task_idx}.pth.tar")
        torch.save(model.state_dict(), checkpoint_path)

if __name__ == '__main__':
    main()
