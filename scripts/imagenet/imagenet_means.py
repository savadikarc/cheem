import argparse
import logging
import os
import time
from pathlib import Path
from collections import OrderedDict
from contextlib import suppress
from datetime import datetime
from functools import partial
from copy import deepcopy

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
import pandas as pd
import random

import hydra
from omegaconf import DictConfig, OmegaConf

from timm import utils
from timm.models import create_model
from timm.data import create_dataset, create_loader

# from cheem.models.op_factories import op_factory
# from cheem.utils.backbone_iterators import BACKBONE_ITERATORS
from cheem.utils.mean_functions import vit_cls_token_mean

from cheem.wrappers import ContinualMoE
from cheem.modules.blocks import CHEEM_BLOCKS, CHEEM_ITERATORS
from cheem.trainers.finetune_trainer import FinetuneTrainer
from cheem.dist import DistConfig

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


def get_model(task_idx, backbone, cfg, config_dir, dist_config):

    if task_idx == 0:
        arch_config = {}
    else:
        arch_config_path = Path(config_dir, f"task_{task_idx}.yaml")
        with open(arch_config_path, "r") as f:
            arch_config = yaml.safe_load(f)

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

    model_class = ContinualMoE # if args.cheem_component in ["attn_proj", "mlp"] else QKVContinualMoE
    model = model_class(
        backbone, 
        arch_config, 
        backbone_iter_func, 
        head_factory,
        stat_funcs=stat_funcs
    )

    return model


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig):

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print(OmegaConf.to_yaml(cfg))

    task_idx = cfg.task_idx
    task_name = cfg.benchmark.task_order[task_idx]

    # Override the parameters
    img_size = cfg.training.img_size
    num_classes = cfg.benchmark.task_config.imagenet.num_classes

    # Set up logging
    time_now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
    log_dir = Path(cfg.output_dir, "logs", f"{task_idx}-{task_name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    logfile = str(Path(log_dir, "evaluate.log"))
    config_dir = Path(cfg.output_dir, "configs")

    # Save the configuration
    cfg_path = Path(log_dir, "evaluate_args.yaml")
    with open(cfg_path, "w") as f:
        OmegaConf.save(cfg, f)

    logger = Logger(log_dir, logfile, cfg.log_wandb)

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
        run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_username, group=task_name, name=f"{task_name}_evaluate")
        # run.config.update(_config.config_dict)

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

    model = get_model(task_idx, backbone, cfg, config_dir, dist_config)

    if cfg.checkpoint is not None:
        # Load the previous checkpoint
        _logger.info(f"Loading checkpoint from {cfg.checkpoint}")
        experts_state_dict = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(experts_state_dict)

    # move model to GPU, enable channels last layout if set
    model.to(device=device)

    _logger.info(f"{model}")

    # TODO: setup distributed training
    # if args.distributed:
    #     if utils.is_primary(args):
    #         _logger.info("Using native Torch DistributedDataParallel.")
    #     model = NativeDDP(model, device_ids=[device], broadcast_buffers=not args.no_ddp_bb, find_unused_parameters=True)

    data_root = os.path.join(cfg.root_dir, cfg.benchmark.task_config.imagenet.root)
    dataset_train = create_dataset(
        "",
        root=data_root,
        split="train",
        is_training=True,
        class_map=None,
        download=False,
        batch_size=cfg.training.batch_size,
        seed=cfg.seed,
        repeats=0,
    )
    mean = backbone.pretrained_cfg["mean"]
    std = backbone.pretrained_cfg["std"]
    _logger.info(f"mean: {mean}, std: {std}")
    loader_train = create_loader(
        dataset_train,
        input_size=(3, img_size, img_size),
        batch_size=cfg.training.batch_size,
        is_training=False,
        use_prefetcher=False,
        interpolation="bicubic",
        mean=mean,
        std=std,
        num_workers=cfg.training.workers,
        distributed=dist_config.distributed,
        crop_pct=1.0,
        pin_memory=True,
        device=device,
    )

    # setup loss function
    loss_fn = nn.CrossEntropyLoss().to(device=device)

    trainer = FinetuneTrainer(
        cfg, 
        model, 
        loader_train, 
        None, 
        loss_fn, 
        None, 
        None, 
        cfg.output_dir, 
        device=device,
        task_idx=task_idx,
        logger=logger
    )
    # Calculate the means
    trainer.calculate_running_means(task_idx)

    # Save the checkpoint
    if dist_config.is_primary():
       checkpoint_path = Path(cfg.output_dir, "means.pth")
       state_dict = trainer.model.state_dict()
       torch.save(state_dict, checkpoint_path)

if __name__ == '__main__':
    main()
