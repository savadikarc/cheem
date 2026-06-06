import os
import logging
from timm import utils

_logger = logging.getLogger(__name__)


class Logger:
    def __init__(self, log_dir, logfile=None, log_wandb=False):
        self.log_dir = log_dir
        utils.setup_default_logging(log_path=logfile)
        self.log_wandb = log_wandb

    def info(self, msg):
        _logger.info(msg)
        
    def log_epoch_summary(self, epoch, lr, train_metrics, eval_metrics):
        utils.update_summary(
            epoch,
            train_metrics,
            eval_metrics,
            filename=os.path.join(self.log_dir, 'summary.csv'),
            lr=lr,
            write_header=epoch==0,
            log_wandb=self.log_wandb,
        )