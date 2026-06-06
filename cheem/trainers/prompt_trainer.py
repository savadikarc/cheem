import time
from collections import OrderedDict
import logging
from pathlib import Path
import torch
import numpy as np
from timm import utils
from sklearn.cluster import KMeans

from .trainer import Trainer


_logger = logging.getLogger(__name__)


class PromptTrainer(Trainer):

    def __init__(
            self, 
            config,
            model, 
            train_loader,
            eval_loader,
            loss_fn,
            optimizer,
            lr_scheduler,
            output_dir, 
            device,
            task_idx,
            logger=None,
            amp=True,
            amp_dtype="float16",
        ):
        super().__init__(
            model, 
            train_loader,
            eval_loader,
            loss_fn,
            optimizer,
            lr_scheduler,
            output_dir, 
            device,
            logger=logger,
            amp=amp,
            amp_dtype=amp_dtype,
        )
        self.config = config
        self.task_idx = task_idx
        self.task_name = self.config.benchmark.task_order[task_idx] if task_idx is not None else None
        self.seed = self.config.seed
        self.model.set_task_idx(task_idx, train=False)
        self.centroids = None
        self.centroid_task_ids = None
        self.flops = []

    def set_task_idx(self, task_idx, train=False):
        self.task_idx = task_idx
        self.task_name = self.config.benchmark.task_order[task_idx]
        self.model.set_task_idx(task_idx, train=train)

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

        _logger.info("Calculating the centroids.")
        # Calculate the centroids
        self.model.set_task_idx(0)
        centroids = self.find_centroids()
        self.centroids = centroids if self.centroids is None else torch.cat([self.centroids, centroids], dim=0)
        task_ids = centroids.new_ones(centroids.shape[0]) * self.task_idx
        self.centroid_task_ids = task_ids if self.centroid_task_ids is None else torch.cat([self.centroid_task_ids, task_ids], dim=0)

        # Calculate the FLOPS
        _logger.info("Calculating the FLOPS.")
        self.model.set_task_idx(self.task_idx)
        self.calculate_flops()

    @torch.no_grad()
    def find_centroids(
            self,
            log_suffix='',
        ):

        self.model.eval()

        features = []
        with torch.no_grad():
            for batch_idx, (input, target) in enumerate(self.train_loader):\

                input = input.to(self.device)
                # target = target.to(device)

                output, _ = self.model_forward(input, return_features=True)

                assert output.ndim == 2
                # Normalize
                output = output / output.norm(dim=-1, keepdim=True)
                features.append(output)

                if self.device.type == 'cuda':
                    torch.cuda.synchronize()

        features = torch.cat(features, dim=0).detach().cpu().numpy()
        
        cluster_centers = []
        _logger.info(f"Running KMeans, Features shape: {features.shape}")
        kmeans = KMeans(n_clusters=self.config.training.num_clusters, random_state=0).fit(features)
        cluster_centers = torch.tensor(kmeans.cluster_centers_)

        return cluster_centers.to(self.device)
    
    def calculate_flops(
            self,
            log_suffix='',
        ):
        self.model.eval()
        input = torch.randn(1, 3, 224, 224).to(self.device)
        with torch.profiler.profile(with_flops=True) as profiler:
            self.model_forward(input, return_features=True) # Don't calculate the head
        
        gflops = sum(k.flops for k in profiler.key_averages()) / 1e9
        _logger.info(f"FLOPS: {gflops:.2f} GFLOPS")
        self.flops.append(gflops)
        
        return gflops

    @torch.no_grad()
    def evaluate(
            self,
            log_suffix='',
        ):
        _logger.info(f"Evaluating task {self.task_idx}.")
        return self.validate(log_suffix=log_suffix)
        

    @torch.no_grad()
    def evaluate_agnostic(
            self,
            log_suffix='',
        ):

        _logger.info(f"Evaluating task {self.task_idx} with task ID inference.")

        losses_m = utils.AverageMeter()
        top1_m = utils.AverageMeter()
        top5_m = utils.AverageMeter()

        self.model.eval()

        print(self.centroids.shape)
        print(self.centroid_task_ids.shape)
        print(self.centroid_task_ids)

        for batch_idx, (input, target) in enumerate(self.eval_loader):
            input = input.to(device=self.device)
            target = target.to(device=self.device)

            self.model.set_task_idx(0)
            features, _ = self.model_forward(input, return_features=True)
            features = features / features.norm(dim=-1, keepdim=True)
            b, dim = features.shape
            # closest centroid
            dist = torch.cdist(features, self.centroids, p=2)
            # Get topk closest centroids
            close_centroids = torch.topk(dist, 1, dim=-1, largest=False).indices
            # Get the task ids of the closest centroids
            close_task_ids = torch.gather(self.centroid_task_ids, 0, close_centroids.view(-1)).view(b, 1)
            # Get the task id of the most common centroid
            pred_task_idx = torch.mode(close_task_ids, dim=-1).values
            incorrect_prediction_mask = pred_task_idx != self.task_idx

            self.model.set_task_idx(self.task_idx)

            output, loss = self.model_forward(input, target, self.loss_fn)

            # set the target of the incorrect task prediction to the largest integer allowed by the dtype
            target[incorrect_prediction_mask] = -1
            acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))

            losses_m.update(loss.item(), input.size(0))
            top1_m.update(acc1.item(), output.size(0))
            top5_m.update(acc5.item(), output.size(0))

        log_name = 'Test' + log_suffix
        _logger.info(
            f'{log_name}: '
            f'Loss: {losses_m.avg:>6.3f}  '
            f'Acc@1: {top1_m.avg:>7.3f}  '
            f'Acc@5: {top5_m.avg:>7.3f}'
        )

        metrics = OrderedDict([('loss', losses_m.avg), ('top1', top1_m.avg), ('top5', top5_m.avg)])

        return metrics
    
    def print_info(self):
        if self.is_primary():
            # _logger.info(self.model)
            try:
                num_classes = self.config.benchmark.task_config[self.task_name]["num_classes"]
            except:
                num_classes = 10
            mparams = sum([m.numel() for m in self.model.parameters()])
            # Number of parameters without the head
            num_params_head = self.model.backbone.num_features * num_classes + num_classes
            params_without_head = mparams - num_params_head
            mparams_trainable = sum([m.numel() for m in self.model.parameters() if m.requires_grad])
            mparams_trainable_wo_head = mparams_trainable - num_params_head

            _logger.info(f'Parameters: {mparams/1e6:.3f}')
            _logger.info(f'Trainable Parameters: {mparams_trainable/1e6:.3f}')
            _logger.info(f'Parameters without head: {params_without_head/1e6:.3f}')
            _logger.info(f'Trainable Parameters without head: {mparams_trainable_wo_head/1e6:.3f}')


class DIKITrainer(PromptTrainer):

    def before_train(self):

        _logger.info("Calculating the mean and var.")
        # Calculate the centroids
        self.model.set_task_idx(0)
        mean, var = self.find_mean_var()
        self.model.set_task_idx(self.task_idx, train=True)
        self.model.set_task_dist(mean, var)

    def after_train(self):
        # Calculate the FLOPS
        _logger.info("Calculating the FLOPS.")
        self.model.set_task_idx(self.task_idx)
        self.calculate_flops()
        _logger.info(f"Updating the max task idx to {self.task_idx}.")
        self.model.max_task_idx = self.task_idx

    @torch.no_grad()
    def find_mean_var(
            self,
            log_suffix='',
        ):

        self.model.eval()

        features = []
        with torch.no_grad():
            for batch_idx, (input, target) in enumerate(self.train_loader):\

                input = input.to(self.device)
                # target = target.to(device)

                output, _ = self.model_forward(input, return_frozen_features=True)

                assert output.ndim == 2
                features.append(output)

                if self.device.type == 'cuda':
                    torch.cuda.synchronize()

        features = torch.cat(features, dim=0).detach()
        
        mean = features.mean(axis=0)
        delta = features - mean.unsqueeze(0)
        var = delta.t() @ delta / (features.shape[0] - 1)
        var += torch.eye(var.shape[0], device=self.device) * 1e-7

        return mean, var

    @torch.no_grad()
    def evaluate_agnostic(
            self,
            log_suffix='',
        ):

        _logger.info(f"Evaluating task {self.task_idx} with task ID inference.")

        losses_m = utils.AverageMeter()
        top1_m = utils.AverageMeter()
        top5_m = utils.AverageMeter()

        self.model.eval()

        self.model.set_task_idx(None)

        for batch_idx, (input, target) in enumerate(self.eval_loader):
            input = input.to(device=self.device)
            target = target.to(device=self.device)

            output, loss = self.model_forward(input, target, self.loss_fn, mask="seen")
            acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))

            losses_m.update(loss.item(), input.size(0))
            top1_m.update(acc1.item(), output.size(0))
            top5_m.update(acc5.item(), output.size(0))

        log_name = 'Test' + log_suffix
        _logger.info(
            f'{log_name}: '
            f'Loss: {losses_m.avg:>6.3f}  '
            f'Acc@1: {top1_m.avg:>7.3f}  '
            f'Acc@5: {top5_m.avg:>7.3f}'
        )

        metrics = OrderedDict([('loss', losses_m.avg), ('top1', top1_m.avg), ('top5', top5_m.avg)])

        return metrics
