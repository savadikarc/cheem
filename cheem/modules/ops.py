import math
import logging
import torch
import torch.nn as nn

_logger = logging.getLogger(__name__)

class LoRA(nn.Module):

    def __init__(self, base_layer: nn.Linear, rank, alpha):
        super(LoRA, self).__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.A = nn.Linear(self.in_features, rank, bias=False)
        self.B = nn.Linear(rank, self.out_features, bias=False)
        self.scaling = alpha / rank
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, expert_input, expert_output):
        residual = self.B(self.A(expert_input)) * self.scaling
        return expert_output + residual
    
    @property
    def config(self):
        return {
            "name": "lora",
            "rank": self.rank,
            "alpha": self.alpha,
        }
    

class Linear(nn.Linear):

    def __init__(self, base_layer: nn.Linear, transfer=False) -> None:
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        bias = base_layer.bias is not None
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.transfer = transfer
        super().__init__(in_features, out_features, bias, device, dtype)
        if transfer:
            _logger.info("Transferring weights from base layer")
            self.init_from_base(base_layer)
    
    @torch.no_grad()
    def init_from_base(self, base_layer: nn.Linear):
        self.weight.data.copy_(base_layer.weight.data)
        if self.bias is not None:
            self.bias.data.copy_(base_layer.bias.data)

    @property
    def config(self):
        return {
            "name": "linear",
            "transfer": self.transfer,
        }


class Identity(nn.Identity):
    
    def __init__(self, base_layer):
        super(Identity, self).__init__()

    @property
    def config(self):
        return {
            "name": "identity",
        }


class Zero(nn.Module):
    
    def __init__(self, base_layer):
        super().__init__()

    def forward(self, x):
        return (x * 0.).detach() # Detach from the computational graph to avoid backpropagation
    
    @property
    def config(self):
        return {
            "name": "zero",
        }


OPERATION_TO_CLS = {
    "identity": Identity,
    "linear": Linear,
    "lora": LoRA,
    "zero": Zero,
}
