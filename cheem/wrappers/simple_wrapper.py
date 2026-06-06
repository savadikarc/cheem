from typing import Callable, Dict, Iterable, Tuple, Any, Optional, Union
from collections import OrderedDict
from copy import deepcopy
import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from timm.models.vision_transformer import VisionTransformer

_logger = logging.getLogger(__name__)


class ClsHead(nn.Module):

    def __init__(self, min_task_idx=1):
        super().__init__()
        self.heads = nn.ModuleDict()
        self.min_task_idx = min_task_idx

    def __setitem__(self, task_idx, head):
        self.heads[str(task_idx)] = head

    def __getitem__(self, task_idx):
        return self.heads[str(task_idx)]
    
    def keys(self):
        return self.heads.keys()
    
    def values(self):
        return self.heads.values()
    
    def items(self):
        return self.heads.items()

    def forward(self, x, task_idx, mask="seen"):
        assert mask in ["current", "seen"], "Mask must be either 'current' or 'seen'."
        head_out = []
        for t in range(self.min_task_idx, task_idx + 1):
            out = self.heads[str(t)](x)
            head_out.append(out)
        head_out = torch.cat(head_out, dim=1)
        if mask == "current":
            cls_start = self.cls_start(task_idx)
            cls_end = self.cls_end(task_idx)
            head_out[:, :cls_start] = -float("inf")
            head_out[:, cls_end:] = -float("inf")
        return head_out
    
    def num_classes(self, task_idx):
        return sum([head.out_features for t, head in self.heads.items() if int(t) <= task_idx])
    
    def cls_start(self, task_idx):
        return sum([head.out_features for t, head in self.heads.items() if int(t) < task_idx])
    
    def cls_end(self, task_idx):
        return sum([head.out_features for t, head in self.heads.items() if int(t) <= task_idx])


class SimpleWrapper(nn.Module):

    def __init__(
            self,
            backbone: VisionTransformer, 
            backbone_iterator: Callable[[nn.Module], Iterable[Tuple[nn.Module, nn.Module]]],
            head_factory: Callable[[int], nn.Module],
        ):
        super().__init__()
        
        self.backbone = backbone
        self.backbone_iterator = backbone_iterator

        self.heads = head_factory(self.backbone)

        self.head_boundaries = {}

    def set_task_idx(self, task_idx: int):
        self.task_idx = task_idx
        # All heads are trainable in EWC. Let other methods
        # override this behavior if needed.
        # for t in range(1, self.task_idx+1):
        #     self.heads[str(t)].requires_grad_(True)

    def iter_backbone(self) -> Iterable[Tuple[str, nn.Module]]:
        yield from self.backbone_iterator(self.backbone)

    def grad_off(self):
        self.requires_grad_(False)

    def forward(self, x, mask="seen", return_features=False):
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        if return_features:
            return x
        x = self.heads(x, self.task_idx, mask=mask)

        return x


class PromptWrapper(SimpleWrapper):

    def __init__(
            self,
            backbone: VisionTransformer, 
            backbone_iterator: Callable[[nn.Module], Iterable[Tuple[nn.Module, nn.Module]]],
            head_factory: Callable[[int], nn.Module],
            prompt_length: int,
            num_tasks: int,
            prompt_layers=[0],
        ):
        super().__init__(backbone, backbone_iterator, head_factory)
        self.prompt_length = prompt_length
        self.num_tasks = num_tasks
        self.prompt_layers = prompt_layers
        self.init_prompts()

    def set_task_idx(self, task_idx: int, train=True):
        self.task_idx = task_idx
        self.grad_off()
        if train and task_idx is not None and task_idx > 0:
            self.prompts[str(task_idx)].requires_grad_(True)
            self.heads[str(task_idx)].requires_grad_(True)

    def init_prompts(self):
        embed_dim = self.backbone.embed_dim
        self.prompts = nn.ParameterDict() # task_idx -> prompts
        for task_idx in self.heads.keys():
            prompts = nn.ParameterList()
            for layer in self.prompt_layers:
                prompt = nn.Parameter(torch.randn(self.prompt_length, embed_dim))
                nn.init.normal_(prompt, std=1e-6)
                prompts.append(prompt)
            self.prompts[task_idx] = prompts

    def init_prompt_hooks(self):
        self.hook_handles = []
        for layer_num, (layer_name, layer) in enumerate(self.iter_backbone()):
            if layer_num in self.prompt_layers:
                handle = layer.register_forward_pre_hook(self.prompt_hook(layer_num), with_kwargs=True)
                self.hook_handles.append(handle)

    def prompt_hook(self, layer):
        
        def hook(module, input, kwargs):
            if self.task_idx == 0:
                return input
            x = input[0]
            prompt = self.prompts[str(self.task_idx)][layer]
            prompt = prompt.unsqueeze(0).repeat(x.size(0), 1, 1)
            x = torch.cat([x, prompt], dim=1)
            return x, kwargs
        
        return hook

    def forward(self, x, mask="current", return_features=False):
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        if return_features:
            return x
        x = self.heads(x, self.task_idx, mask=mask)

        return x

    def state_dict(self, *args, **kwargs):
        _state_dict = super().state_dict(*args, **kwargs)
        state_dict = OrderedDict()
        for k, v in _state_dict.items():
            if "backbone" in k:
                continue
            state_dict[k] = v


class DIKIWrapper(PromptWrapper):

    def __init__(self, backbone: VisionTransformer, backbone_iterator, head_factory, prompt_length: int, num_tasks: int, prompt_layers=[0]):
        super().__init__(backbone, backbone_iterator, head_factory, prompt_length, num_tasks, prompt_layers)
        self.task_distributions: dict[int, torch.distributions.Distribution] = dict()
        self.batch_scale = None
        self.max_task_idx = -1
        self.prompt_layer_offset = self.prompt_layers[0]

    def set_task_idx(self, task_idx: int, train=True):
        self.task_idx = task_idx
        self.grad_off()
        if train and task_idx is not None and task_idx > 0:
            for prompt in self.prompts:
                prompt[task_idx-1].requires_grad_(True)
            self.heads[str(task_idx)].requires_grad_(True)

    def init_prompts(self):
        embed_dim = self.backbone.embed_dim
        self.prompts = nn.ParameterList() # task_idx -> prompts
        for layer in self.prompt_layers:
            prompts = nn.ParameterList()
            for task_idx in self.heads.keys():
                kprompt = nn.Parameter(torch.randn(self.prompt_length, embed_dim))
                nn.init.normal_(kprompt, std=1e-6)
                vprompt = nn.Parameter(torch.zeros(self.prompt_length, embed_dim))
                prompt = nn.ParameterList([kprompt, vprompt])
                prompts.append(prompt)
            self.prompts.append(prompts)

    def prompt_hook(self, layer):
        
        def hook(module, input, kwargs):
            if self.task_idx == 0:
                return input
            x = input[0]
            
            prompt_idx = layer - self.prompt_layer_offset
            kprompt = torch.stack([self.prompts[prompt_idx][t][0] for t in self.batch_task_ids], dim=0)
            vprompt = torch.stack([self.prompts[prompt_idx][t][1] for t in self.batch_task_ids], dim=0)
            kwargs["kprompt"] = kprompt
            kwargs["vprompt"] = vprompt
            kwargs["diki_scale"] = self.batch_scale
            return x, kwargs
        
        return hook
    
    def backbone_forward(self, x):
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        return x
    
    def set_task_dist(self, mean, var):
        distribution = torch.distributions.MultivariateNormal(mean, covariance_matrix=var)
        self.task_distributions[self.task_idx] = distribution

    def gaussian_log_likelihood(self, task, x):
        distribution = self.task_distributions[task]
        return distribution.log_prob(x)
    
    def forward(
            self, 
            x, 
            mask="current", 
            return_frozen_features=False, 
            return_features=False
        ):

        task_idx = self.task_idx
        self.task_idx = 0
        frozen_features = self.backbone_forward(x).detach()
        # Normalize
        frozen_features = frozen_features / frozen_features.norm(dim=-1, keepdim=True)
        self.task_idx = task_idx
        if return_frozen_features:
            return frozen_features

        task_idx = self.max_task_idx if self.task_idx is None else self.task_idx

        # Get the log probs for each task
        log_probs = []
        for t in range(1, task_idx + 1):
            log_probs.append(self.gaussian_log_likelihood(t, frozen_features))
        log_probs = torch.stack(log_probs, dim=1)

        # Infer task idx if not provided
        if self.task_idx is None:
            self.batch_task_ids = log_probs.argmax(dim=1)
        else:
            self.batch_task_ids = torch.ones(x.size(0), dtype=torch.long) * (self.task_idx-1)

        dim = self.backbone.embed_dim
        # Following the DIKI paper
        # https://github.com/lloongx/DIKI/blob/main/DIKI/DIKI.py#L171
        batch_idx = torch.arange(x.size(0), device=x.device)
        self.batch_scale = torch.sigmoid(log_probs[batch_idx, self.batch_task_ids]/dim - 1.)

        x = self.backbone_forward(x)

        if return_features:
            return x

        x = self.heads(x, task_idx, mask=mask)

        if self.task_idx is None:
            assert mask == "seen"
            for b, t in enumerate(self.batch_task_ids+1):
                cls_start = self.heads.cls_start(t)
                cls_end = self.heads.cls_end(t)
                x[b, :cls_start] = -float("inf")
                x[b, cls_end:] = -float("inf")

        return x


class FinetuneWrapper(SimpleWrapper):

    def __init__(
            self, 
            backbone: VisionTransformer, 
            backbone_iterator: Callable[[Any], Iterable[Tuple]], 
            head_factory: Callable[[int], Any]
        ):
        super().__init__(backbone, backbone_iterator, head_factory)
        self.backbone_backup = deepcopy(backbone)

    def set_task_idx(self, task_idx: int, train=True):
        self.task_idx = task_idx
        self.requires_grad_(True)
        if train and task_idx > 0:
            self.heads[str(self.task_idx)].requires_grad_(True)

    @torch.no_grad()
    def reset_backbone(self):
        self.backbone.load_state_dict(self.backbone_backup.state_dict())

    def forward(self, x):
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        x = self.heads.heads[str(self.task_idx)](x)

        return x
    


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

    def forward(self, input, output):
        residual = self.B(self.A(input)) * self.scaling
        return output + residual


class LoRAWrapper(SimpleWrapper):

    def __init__(
            self, 
            backbone: VisionTransformer, 
            backbone_iterator: Callable[[Any], Iterable[Tuple]], 
            head_factory: Callable[[int], Any],
            num_tasks,
            lora_rank=32,
            lora_alpha=64,
        ):
        super().__init__(backbone, backbone_iterator, head_factory)
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.num_tasks = num_tasks

        self.init_lora()
        self.attach_lora_hooks()

    def attach_lora_hooks(self):
        self.hook_handles = []
        for l, (layer_name, layer) in enumerate(self.iter_backbone()):
            handle = layer.register_forward_hook(self.lora_hook(l))
            self.hook_handles.append(handle)

    def init_lora(self):
        self.lora_layers = nn.ModuleList()
        for l, (layer_name, layer) in enumerate(self.iter_backbone()):
            task_adapters = nn.ModuleDict()
            for t in range(1, self.num_tasks+1):
                lora = LoRA(layer, self.lora_rank, self.lora_alpha)
                task_adapters[str(t)] = lora
            self.lora_layers.append(task_adapters)

    def lora_hook(self, layer):
        
        def hook(module, input, output):
            if self.task_idx == 0:
                return output

            lora = self.lora_layers[layer][str(self.task_idx)]
            output = lora(input[0], output)
            return output
        
        return hook
    
    def set_task_idx(self, task_idx: int, train=True):
        self.task_idx = task_idx
        self.grad_off()
        if train and task_idx > 0:
            for l, layer in enumerate(self.lora_layers):
                layer[str(task_idx)].requires_grad_(True)
            
            # Head
            self.heads[str(task_idx)].requires_grad_(True)

    def forward(self, x, return_features=False):
        
        x = self.backbone.forward_features(x)
        x = self.backbone.forward_head(x, pre_logits=True)
        if return_features:
            return x
        x = self.heads.heads[str(self.task_idx)](x)

        return x
