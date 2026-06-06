import time
import logging
from pathlib import Path
import torch
import numpy as np
import yaml

from .trainer import Trainer
from ..plotting_utils import plot_block_similarities
from ..evolutionary_search.ea import EvolutionSearcher


_logger = logging.getLogger(__name__)

class SupernetTrainer(Trainer):

    def __init__(
            self, 
            config,
            model, 
            sampler,
            train_loader,
            eval_loader,
            loss_fn,
            optimizer,
            lr_scheduler,
            output_dir, 
            device,
            task_idx=None,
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
        self.sampler = sampler
        self.task_idx = task_idx
        self.task_name = self.config.benchmark.task_order[task_idx] if task_idx is not None else None
        self.seed = self.config.seed

    def set_task_idx(self, task_idx):
        self.task_idx = task_idx
        self.task_name = self.config.benchmark.task_order[task_idx]

    def before_train(self):
        if self.config.training.explore_probability >= 1.:
            _logger.info("Pure Exploration.")
            self.mode = "explore"
            self.use_exp_expl_sampling = False
            return
        
        # Calculate the running stats
        for task_idx in range(self.task_idx):
            self.model.register_stat_hooks(task_idx)
            self.calculate_running_means(task_idx)
            # Remove the hooks for task_idx
            self.model.remove_stat_hooks()

        self.model.calculate_similarities()
        self.sampler.update_probabilities()

        stats_save_dir = Path(self.output_dir, "stats", self.task_name)
        stats_save_dir.mkdir(parents=True, exist_ok=True)
        plot_block_similarities(
            self.model, 
            self.sampler,
            self.task_idx, 
            self.config.benchmark.task_order, 
            stats_save_dir, 
            normalize_similarities=self.config.training.normalize_similarities, 
            log_wandb=self.config.log_wandb
        )

        self.mode = "exploit"
        self.use_exp_expl_sampling = True

    def after_train_epoch(self, epoch):
        if not self.use_exp_expl_sampling:
            return
        
        r = np.random.random_sample()
        self.mode = "explore" if r < self.config.training.explore_probability else "exploit"
        _logger.info(f"Mode: {self.mode}")

    def model_forward(self, input, target=None, loss_fn=None):
        expert_ids = self.sampler.sample_ops(seed=self.seed, constant_sample_per_worker=True, mode=self.mode)
        loss = None
        with self.amp_autocast():
            output = self.model(input, expert_ids=expert_ids)
            if loss_fn is not None:
                loss = loss_fn(output, target)
        return output, loss

    def after_train(self):

        # Evolutionary search
        ea_log_dir = Path(self.output_dir, "ea_search")
        if self.is_primary():
            ea_log_dir.mkdir(parents=True, exist_ok=True)
        # Set model to eval
        self.model.eval()

        searcher = EvolutionSearcher(
            self.model, 
            self.sampler,
            self.eval_loader, 
            self.config.training.evolutionary_search, 
            self.amp_autocast, 
            self.device,
            ea_log_dir,
            self.task_idx,
            seed=self.config.seed,
            rank=self.rank,
            local_rank=self.local_rank,
            distributed=self.distributed,
            world_size=self.world_size,
            unit_test=self.config.unit_test,
            debug=False
        )

        t = time.time()
        searcher.search()

        search_time = (time.time() - t) / 3600
        if self.is_primary():

            # Save the config
            # Select the best performing architecture
            top_arch_ids = searcher.keep_top_k[searcher.select_num][0]

            # Chose the arch in the supermodel so that config is generated
            self.model.choose_ops(top_arch_ids)
            # Get the configs of the selected experts
            expert_config = self.model.config

            # Save to a temp file
            config_path = Path(self.output_dir, "configs")
            config_path.mkdir(parents=True, exist_ok=True)
            temp_config_path = Path(config_path, f"task_{self.task_idx}.yaml")
            with open(temp_config_path, "w") as f:
                yaml.dump(expert_config, f)

    @torch.no_grad()
    def calculate_running_means(
            self,
            task_idx,
            log_suffix='',
        ):
    
        self.model.eval()

        # For each task mapping, calculate the means for the current task
        _logger.info(f"Computing means for task {task_idx}.")
        # batch_time_m = utils.AverageMeter()
        for batch_idx, (input, target) in enumerate(self.train_loader):

            input = input.cuda()
            target = target.cuda()

            with self.amp_autocast():
                output = self.model(input, task_idx=task_idx, return_features=True)

            if self.device.type == 'cuda':
                torch.cuda.synchronize()

    def print_model_stats(self):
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
