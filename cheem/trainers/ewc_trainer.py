import time
from collections import OrderedDict
from itertools import zip_longest
import logging
from pathlib import Path
import torch
import numpy as np
from timm import utils
from sklearn.cluster import KMeans

from .trainer import Trainer


_logger = logging.getLogger(__name__)


class EWCTrainer(Trainer):

    def __init__(
            self, 
            config,
            model, 
            loss_fn,
            output_dir, 
            device,
            ewc_lambda=1.,
            decay_factor=0.9,
            logger=None,
            amp=True,
            amp_dtype="float16",
        ):
        super().__init__(
            model, 
            None,
            None,
            loss_fn,
            None,
            None,
            output_dir, 
            device,
            logger=logger,
            amp=amp,
            amp_dtype=amp_dtype,
        )
        self.config = config
        self.seed = self.config.seed
        self.ewc_lambda = ewc_lambda
        self.decay_factor = decay_factor

    def before_train_epoch(self, epoch):
        self.penalty = utils.AverageMeter()

    def after_train_epoch(self, epoch):
        avg_penalty = self.penalty.avg
        _logger.info(f"Epoch: {epoch},  EWC penalty: {avg_penalty:.4f}")

    def set_task_idx(self, task_idx):
        self.task_idx = task_idx
        self.task_name = self.config.benchmark.task_order[task_idx]
        self.model.set_task_idx(task_idx)

    def update_loaders(self, train_loader=None, eval_loader=None):
        if train_loader is not None:
            self.train_loader = train_loader
        if eval_loader is not None:
            self.eval_loader = eval_loader

    def update_optimizer_and_scheduler(self, optimizer, lr_scheduler=None):
        self.optimizer = optimizer
        if lr_scheduler is not None:
            self.lr_scheduler = lr_scheduler
        self.setup_checkpointing(self.output_dir)

    def after_train(self):
        
        importances = self.calculate_importances()
        self.update_importances(importances, decay_factor=self.decay_factor)
        self.save_parameters()
        self.print_importance_info()

    def save_parameters(self):
        self.prev_parameters = {n: p.data.clone() for n, p in self.model.named_parameters() if n in self.imp.keys()}
        for k, p in self.prev_parameters.items():
            p.requires_grad = False

    # Adapted from external/avalanche/avalanche/training/plugins/ewc.py
    def update_importances(self, cur_imp, decay_factor=1.):
        if self.task_idx < 2:
            self.imp = cur_imp
            return

        for (k1, old_imp), (k2, curr_imp) in zip_longest(
            self.imp.items(),
            cur_imp.items(),
            fillvalue=(None, None),
        ):
            if k1 is None:
                assert k2 is not None
                assert curr_imp is not None
                self.imp[k2] = curr_imp
                continue

            assert k1 == k2, f"Expected the same key, got k1={k1} and k2={k2}"
            assert curr_imp is not None
            assert old_imp is not None
            assert k2 is not None

            self.imp[k1] = decay_factor * old_imp + curr_imp
    
    def after_backward(self):
        if self.task_idx < 2:
            return

        ewc_penalty = torch.tensor(0.0).float().to(self.device)
        for n, p in self.model.named_parameters():
            if n in self.imp.keys():
                ewc_penalty = ewc_penalty + self.ewc_lambda * (
                    self.imp[n] * 
                    (p - self.prev_parameters[n]) ** 2
                ).sum()

        self.penalty.update(ewc_penalty.item())
        
        # Backward on the penalty separately as loss is scaled
        # if automatic mixed precision is used
        ewc_penalty.backward()

    def init_importances(self):
        # Initialize the importance matrix
        importance_keys = []
        for layer_name, layer in self.model.iter_backbone():
            for n, p in layer.named_parameters():
                if p.requires_grad:
                    key = f"backbone.{layer_name}.{n}"
                    importance_keys.append(key)
        # Heads for all the tasks till now
        for t in range(1, self.task_idx+1):
            for n, p in self.model.heads[str(t)].named_parameters():
                if p.requires_grad:
                    key = f"heads.heads.{t}.{n}"
                    importance_keys.append(key)

        imp = {n: torch.zeros_like(param) for n, param in self.model.named_parameters() if n in importance_keys}
        return imp

    def calculate_importances(
            self,
            log_suffix='',
        ):

        self.model.eval()

        # For each task mapping, calculate the means for the current task
        _logger.info(f"Computing importances for task {self.task_idx}.")
        importances = self.init_importances()
        
        for batch_idx, (input, target) in enumerate(self.train_loader):

            input = input.cuda()
            target = target.cuda()

            output, loss = self.model_forward(input, target=target, loss_fn=self.loss_fn, mask="current")
            self.backward(loss)

            for n, p in self.model.named_parameters():
                if n in importances.keys():
                    importances[n] += p.grad.data.clone() ** 2

            if self.device.type == 'cuda':
                torch.cuda.synchronize()

            if batch_idx % self.config.training.log_interval == 0:
                _logger.info(f"Batch {batch_idx}/{len(self.train_loader)}")

        for n, imp in importances.items():
            importances[n] = imp / len(self.train_loader)

        return importances

    @torch.no_grad()
    def evaluate(
            self,
            log_suffix='',
        ):
        _logger.info(f"Evaluating task {self.task_idx}.")
        return self.validate(log_suffix=log_suffix)
    
    @torch.no_grad()
    def print_info(self):
        # Print the number of parameters
        head_trainable_params = sum(p.numel() for p in self.model.heads[str(self.task_idx)].parameters() if p.requires_grad)
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad) - head_trainable_params
        _logger.info(f"Trainable parameters: {trainable_params}")
        _logger.info(f"Trainable head parameters: {head_trainable_params}")

    @torch.no_grad()
    def print_importance_info(self):
        # Print the importance values in scientific notation
        _logger.info("Number of layers: {}".format(len(self.imp)))
        for n, imp in self.imp.items():
            magnitude = torch.sqrt((imp**2).sum()).item()
            _logger.info(f"Importance for {n}: {magnitude:.2e}")

    def state_dict(self):
        return {
            "task_idx": self.task_idx,
            "imp": self.imp,
            "prev_parameters": self.prev_parameters,
            "model_state_dict": self.model.state_dict(),
        }
    
    def load_state_dict(self, state_dict):
        self.task_idx = state_dict["task_idx"]
        self.imp = {k: v.to(self.device) for k, v in state_dict["imp"].items()}
        # Normalize between 0 and 1
        max_val = max([imp.max() for imp in self.imp.values()])
        for n, imp in self.imp.items():
            imp /= max_val
        self.prev_parameters = {k: v.to(self.device) for k, v in state_dict["prev_parameters"].items()}
        self.print_importance_info()
