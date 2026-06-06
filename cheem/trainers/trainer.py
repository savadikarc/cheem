import logging
from contextlib import suppress
from collections import OrderedDict
from functools import partial
import time

import torch
from torch.utils.data import DataLoader

from timm import utils
from timm.utils import NativeScaler


_logger = logging.getLogger(__name__)

class ControlMixin:

    def before_train(self):
        pass

    def after_train(self):
        pass

    def before_forward(self, input, target):
        return input, target
    
    def after_forward(self, input, target):
        return input, target

    def before_train_epoch(self, epoch):
        pass

    def after_train_epoch(self, epoch):
        pass

    def before_backward(self):
        pass

    def after_backward(self):
        pass


class DistributedMixin:

    def __init__(self, distributed, rank, local_rank, world_size):
        self.distributed = distributed
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size

    def is_primary(self):
        return self.rank == 0 and self.local_rank == 0
    
    def is_distributed(self):
        return self.distributed


# Simple trainer class implementing the training and evaluation loop
class Trainer(ControlMixin, DistributedMixin):

    def __init__(
            self, 
            model, 
            train_loader,
            eval_loader,
            loss_fn,
            optimizer,
            lr_scheduler,
            output_dir, 
            device,
            logger=None,
            amp=True,
            amp_dtype="float16",
            log_interval=100,
        ):

        self.model = model
        self.train_loader: DataLoader = train_loader
        self.eval_loader: DataLoader = eval_loader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.output_dir = output_dir
        self.device = torch.device(device)
        self.logger = logger
        self.setup_amp(amp, amp_dtype)
        self.setup_checkpointing(output_dir)
        self.log_interval = log_interval

        # For now, hardcode all distributed params
        DistributedMixin.__init__(self, False, 0, 0, 1)
    
    def setup_amp(self, amp, amp_dtype):
        
        loss_scaler = None
        amp_autocast = suppress

        assert amp_dtype in ('float32', 'float16', 'bfloat16')

        amp_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[amp_dtype]
        if amp:
            amp_autocast = partial(torch.autocast, device_type=self.device.type, dtype=amp_dtype)
            if self.device.type in ('cuda',) and amp_dtype == torch.float16:
                # loss scaler only used for float16 (half) dtype, bfloat16 does not need it
                loss_scaler = NativeScaler(device=self.device.type)
                _logger.info('Using native Torch AMP. Training in mixed precision.')

        self.amp_autocast = amp_autocast
        self.loss_scaler = loss_scaler
        
    def setup_checkpointing(self, output_dir):
        self.saver = utils.CheckpointSaver(
            model=self.model,
            optimizer=self.optimizer,
            args=None,
            model_ema=None,
            amp_scaler=self.loss_scaler,
            checkpoint_dir=output_dir,
            recovery_dir=output_dir,
            decreasing=False,
            max_history=1
        )

    def log_and_save(self, epoch, train_metrics, eval_metrics):
        if not self.is_primary():
            return

        lrs = [param_group['lr'] for param_group in self.optimizer.param_groups]
        lr = sum(lrs) / len(lrs)
        if self.logger is not None:
            self.logger.log_epoch_summary(epoch, lr, train_metrics, eval_metrics)

        best_metric, best_epoch = self.saver.save_checkpoint(epoch, metric=eval_metrics['top1'])

    def train(self, epochs):

        self.before_train()
        
        for epoch in range(epochs):
            self.before_train_epoch(epoch)
            train_metrics = self.train_one_epoch(epoch)
            self.after_train_epoch(epoch)
            
            eval_metrics = self.validate()

            self.log_and_save(epoch, train_metrics, eval_metrics)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step(epoch+1, eval_metrics['loss'])
        
        self.after_train()

    def model_forward(self, input, target=None, loss_fn=None, **kwargs):
        loss = None
        with self.amp_autocast():
            output = self.model(input, **kwargs)
            input, target = self.after_forward(input, target)
            if loss_fn is not None:
                loss = loss_fn(output, target)
        return output, loss
    
    def backward(self, loss):
        self.optimizer.zero_grad()
        if self.loss_scaler is not None:
            self.loss_scaler(
                loss,
                self.optimizer,
                clip_grad=None,
            )
        else:
            loss.backward()
            self.optimizer.step()

    def train_one_epoch(
        self,
        epoch,
    ):
        update_time_m = utils.AverageMeter()
        data_time_m = utils.AverageMeter()
        losses_m = utils.AverageMeter()

        self.model.train()

        updates_per_epoch = len(self.train_loader)
        num_updates = epoch * updates_per_epoch

        data_start_time = update_start_time = time.time()
        update_sample_count = 0

        for batch_idx, (input, target) in enumerate(self.train_loader):

            input, target = input.to(device=self.device), target.to(device=self.device)

            # multiply by accum steps to get equivalent for full update
            data_time_m.update((time.time() - data_start_time))

            input, target = self.before_forward(input, target)

            output, loss = self.model_forward(input, target, self.loss_fn)
            self.before_backward()
            self.backward(loss)
            self.after_backward()

            losses_m.update(loss.item(), input.size(0))
            update_sample_count += input.size(0)

            num_updates += 1

            time_now = time.time()
            update_time_m.update(time.time() - update_start_time)
            update_start_time = time_now

            if self.lr_scheduler is not None:
                self.lr_scheduler.step_update(num_updates=num_updates, metric=losses_m.avg)

            update_sample_count = 0
            data_start_time = time.time()

            if batch_idx % self.log_interval == 0:
                _logger.info(
                    f'Train: {epoch} '
                    f'[{batch_idx}/{len(self.train_loader)}] '
                    f'Time: {update_time_m.val:.3f} ({update_time_m.avg:.3f})  '
                    f'Data: {data_time_m.val:.3f} ({data_time_m.avg:.3f})  '
                    f'Loss: {losses_m.val:#.3g} ({losses_m.avg:#.3g})  '
                )

            # end for

        loss_avg = losses_m.avg

        if self.is_primary():
            lrl = [param_group['lr'] for param_group in self.optimizer.param_groups]
            lr = sum(lrl) / len(lrl)
            _logger.info(
                f'Train: {epoch} '
                f'Loss: {loss_avg:#.3g}  '
                f'LR: {lr:.3e}  '
            )

        return OrderedDict([('loss', loss_avg)])
    
    @torch.no_grad()
    def validate(
        self,
        log_suffix=''
    ):
        losses_m = utils.AverageMeter()
        top1_m = utils.AverageMeter()
        top5_m = utils.AverageMeter()

        self.model.eval()

        for batch_idx, (input, target) in enumerate(self.eval_loader):
            input = input.to(device=self.device)
            target = target.to(device=self.device)

            input, target = self.before_forward(input, target)

            output, loss = self.model_forward(input, target, self.loss_fn)
            if isinstance(output, (tuple, list)):
                output = output[0]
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

    def print_model_stats(self):
        pass
