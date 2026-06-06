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
import pandas as pd
import random

import hydra
from omegaconf import DictConfig, OmegaConf

from timm import utils
from timm.models import create_model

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

    assert task_idx > 0, "ImageNet is considerd the 0th task and handled separately."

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
        run = wandb.init(project=cfg.wandb_project, entity=cfg.wandb_username, group=cfg.exp_name, name=f"{task_name}_evaluate")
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

    model = get_model(task_idx, backbone, cfg, config_dir, dist_config)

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

    # create the train and eval datasets
    task_roots = {name: cfg.benchmark.task_config[name]['root'] for name in cfg.benchmark.task_order}
    data_root = os.path.join(cfg.root_dir, cfg.benchmark.root)
    cache_root = os.path.join(cfg.root_dir, cfg.benchmark.cache_root)
    mean = backbone.pretrained_cfg["mean"]
    std = backbone.pretrained_cfg["std"]
    _logger.info(f"mean: {mean}, std: {std}")
    dataset_test = MTIL(data_root, cfg.benchmark.task_order, task_roots, split="test", cache_dir=cache_root, val_ratio=cfg.benchmark.val_ratio, mean=mean, std=std)

    # setup loss function
    loss_fn = nn.CrossEntropyLoss().to(device=device)

    trainer = FinetuneTrainer(
        cfg, 
        model, 
        None, 
        None, 
        loss_fn, 
        None, 
        None, 
        cfg.output_dir, 
        device=device,
        task_idx=task_idx,
        logger=logger
    )

    # Load the centroids
    centroid_dir = Path(cfg.output_dir, "centroids")
    centroid_file = Path(centroid_dir, f"centroids_{task_idx}.pth.tar")
    centroids_dict = torch.load(centroid_file)
    centroid_labels = []
    centroids = []
    for idx, centroid in centroids_dict.items():
        _logger.info(f"Centroid for task {idx}: {centroid.shape}")
        centroids.append(centroid)
        centroid_labels.append(torch.ones(centroid.shape[0], dtype=torch.long) * idx)
        _logger.info(centroid_labels)
    
    centroids = torch.cat(centroids, dim=0).to(device)
    centroid_task_ids = torch.cat(centroid_labels, dim=0).to(device)

    task_accuracies = []
    agnostic_task_accuracies = []
    for task_idx in range(1, task_idx+1):
        dataset_test.load_task(task_idx-1)
        loader_eval = DataLoader(dataset_test, batch_size=cfg.training.batch_size, shuffle=False, drop_last=False, num_workers=cfg.training.workers)
        trainer.set_task_idx(task_idx, eval_loader=loader_eval)
        eval_metrics = trainer.evaluate()
        task_accuracies.append(eval_metrics["top1"])
        agnostic_eval_metrics = trainer.evaluate_agnostic(centroids, centroid_task_ids)
        agnostic_task_accuracies.append(agnostic_eval_metrics["top1"])

    metrics_dir = Path(cfg.output_dir, "metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Save the accuracies
    agnostic_acc_file = Path(cfg.output_dir, "agnostic_accuracies.yaml")
    all_agnostic_accuracies = collate_accuracies(agnostic_acc_file, agnostic_task_accuracies, task_idx)
    avg_accuracy, avg_forgetting, final_accuracies = calculate_forgetting(all_agnostic_accuracies)
    _logger.info(f"Avg. Acc: {avg_accuracy:.2f}, Avg. Forgetting: {avg_forgetting:.2f}")
    metrics = OrderedDict()
    for task_name, acc in zip(cfg.benchmark.task_order[1:], final_accuracies):
        metrics[task_name] = [acc]
    metrics["avg_accuracy"] = [avg_accuracy]
    metrics["avg_forgetting"] = [avg_forgetting]
    # Save the metrics in a csv file
    metrics_file = Path(metrics_dir, f"agnostic_metrics_{task_idx}.csv")
    df = pd.DataFrame(metrics)
    df.to_csv(metrics_file, index=False)

    acc_file = Path(cfg.output_dir, "accuracies.yaml")
    all_accuracies = collate_accuracies(acc_file, task_accuracies, task_idx)
    avg_accuracy, avg_forgetting, final_accuracies = calculate_forgetting(all_accuracies)
    _logger.info(f"Avg. Acc w/ task ID: {avg_accuracy:.2f}, Avg. Forgetting w/ task ID: {avg_forgetting:.2f}")
    metrics = OrderedDict()
    for task_name, acc in zip(cfg.benchmark.task_order[1:], final_accuracies):
        metrics[task_name] = [acc]
    metrics["avg_accuracy"] = [avg_accuracy]
    metrics["avg_forgetting"] = [avg_forgetting]
    # Save the metrics in a csv file
    metrics_file = Path(metrics_dir, f"metrics_{task_idx}.csv")
    df = pd.DataFrame(metrics)
    df.to_csv(metrics_file, index=False)


def calculate_forgetting(task_accs):
    num_tasks = len(task_accs)
    
    acc_matrix = np.array(task_accs)
    final_accs = acc_matrix[:, -1]
    avg_accuracy = np.mean(final_accs)
    forgetting = []
    # j,k -> acc on task j when the model is trained on task k, i.e., a_k,j
    for j in range(num_tasks-1): # Iter over rows
        a_Tj = acc_matrix[j, -1]
        f = 0
        for l in range(j, num_tasks - 1):
            a_lj = acc_matrix[j, l]
            f = max(f, a_lj - a_Tj)
        forgetting.append(f)
    avg_forgetting = np.mean(forgetting)

    return avg_accuracy, avg_forgetting, final_accs


def collate_accuracies(acc_file, task_accs, task_idx):
    if acc_file.exists():
        with open(acc_file, "r") as f:
            all_accuracies = yaml.safe_load(f)
    else:
        all_accuracies = []

    for _idx, a in enumerate(task_accs):
        try:
            all_accuracies[_idx].append(a)
        except IndexError:
            all_accuracies.append([0.]*(task_idx-1))
            all_accuracies[_idx].append(a)
    
    with open(acc_file, "w") as f:
        yaml.safe_dump(all_accuracies, f)

    return all_accuracies


if __name__ == '__main__':
    main()
