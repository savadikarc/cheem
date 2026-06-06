from abc import ABC, abstractmethod
from functools import partial

import torch
import torch.nn as nn
from timm.layers.helpers import to_2tuple

from .primitives import Primitive


class ContinualModule:

    def __init__(self):
        self.experts: dict[str, Primitive] = nn.ModuleDict()

    def add_expert(self, expert_id: str, expert: nn.Module):
        self.experts[expert_id] = expert

    def rename_expert(self, old_expert_id, new_expert_id):
        self.experts[new_expert_id] = self.experts.pop(old_expert_id)

    def associate_task(self, expert_id, task):
        self.experts[expert_id].associate_task(task)

    def remove_expert(self, expert_id):
        self.experts.pop(expert_id)

    def add_experts(self, experts):
        assert isinstance(experts, dict)
        self.experts.update(experts)

    @property
    def out_dim(self):
        raise NotImplementedError

    @property
    def config(self):
        return {expert_id: expert.config for expert_id, expert in self.experts.items()}

    def add_expert_from_config(self, expert_id, config):
        expert = Primitive.from_config(self, config)
        self.add_expert(expert_id, expert)

    def from_config(self, config):
        for expert_id, expert_config in config.items():
            self.add_expert_from_config(expert_id, expert_config)

    def expert_forward(self, expert_id, expert_input, expert_output):
        expert = self.experts[expert_id]
        primitive = expert.primitive
        if primitive == "identity":
            # Base layer
            expert_output = super().forward(expert_input)
        elif primitive == "skip":
            expert_output = expert(expert_input, expert_output)
        elif primitive == "new":
            expert_output = expert(expert_input, expert_output)
        elif primitive in ["reuse", "adapt"]:
            parent_expert_id = expert.parent_expert_id
            parent_expert_output = self.expert_forward(parent_expert_id, expert_input, expert_output)
            expert_output = expert(expert_input, parent_expert_output)

        return expert_output
    
    def unfreeze(self, expert_id):
        self.requires_grad_(False)
        expert = self.experts[expert_id]
        if len(expert.associated_tasks) == 1:
            # Only enable training when the expert is associated with a single task
            self.experts[expert_id].requires_grad_(True)


class Router(nn.Linear):

    def __init__(
            self, 
            in_features: int, 
            out_features: int, 
            bias: bool = True, 
            device=None, 
            dtype=None,
            topk=1,
        ) -> None:
        assert not bias, "Bias is not supported for Router for now"
        self.topk = topk
        super().__init__(in_features, out_features, bias, device, dtype)

    def is_trainable(self):
        return self.weight.requires_grad

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, x):
        # x: B,N,C
        # Normalize the weights
        w = self.weight / torch.norm(self.weight, dim=1, keepdim=True)
        # Normalize the input
        x = x / torch.norm(x, dim=-1, keepdim=True)
        # Get the cosine similarity between x and each expert
        router_outputs = torch.matmul(x.detach(), w.T).squeeze(-1)[:, 1:] # assume the first token is the cls_token
        topk_outputs, _ = torch.topk(router_outputs, self.topk, dim=-1)
        return topk_outputs


class Routers(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.routers = nn.ModuleDict()

    def add_router(self, expert_id, router_topk, in_dim):
        self.routers[expert_id] = Router(in_dim, 1, bias=False, topk=router_topk)

    def __getitem__(self, expert_id):
        return self.routers[expert_id]

    def items(self):
        return self.routers.items()
    
    def keys(self):
        return self.routers.keys()
    
    def pop(self, expert_id):
        return self.routers.pop(expert_id)

    def is_trainable(self, expert_id):
        return self.routers[expert_id].weight.requires_grad

    def forward(self, x, expert_ids=None):
        router_outputs = []
        expert_order = []
        for expert_id, router in self.routers.items():
            if expert_ids is not None and expert_id not in expert_ids:
                continue
            router_outputs.append(router(x))
            expert_order.append(expert_id)

        return router_outputs, expert_order


class RoutedContinualModule(ContinualModule):

    def __init__(self):
        super().__init__()
        self.routers = Routers()

    @property
    def in_dim(self):
        raise NotImplementedError
    
    def add_router(self, expert_id, router_topk, in_dim):
        self.routers.add_router(expert_id, router_topk, in_dim)

    def add_expert_from_config(self, expert_id, config, router_topk):
        super().add_expert_from_config(expert_id, config)
        self.add_router(expert_id, router_topk, self.in_dim)

    def remove_expert(self, expert_id):
        super().remove_expert(expert_id)
        self.routers.pop(expert_id)

    def router_forward(self, x, expert_ids=None):
        return self.routers(x, expert_ids=expert_ids)
    
    def unfreeze(self, expert_id, train_experts, train_routers):
        self.requires_grad_(False)
        expert = self.experts[expert_id]
        if train_experts and len(expert.associated_tasks) == 1:
            # Only enable training when the expert is associated with a single task
            self.experts[expert_id].requires_grad_(True)
        if train_routers and len(expert.associated_tasks) == 1:
            self.routers[expert_id].requires_grad_(True)

    def from_config(self, config, router_topk):
        for expert_id, expert_config in config.items():
            self.add_expert_from_config(expert_id, expert_config, router_topk)


class ContinualLinear(nn.Linear, ContinualModule):

    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None:
        super().__init__(in_features, out_features, bias, device, dtype)
        super(ContinualModule, self).__init__()

    def forward(self, x, expert_id=None):
        # For now, require expert_id
        assert expert_id is not None
        return self.expert_forward(expert_id, x, None)
    
    def __repr__(self):
        torch_repr = super().__repr__()
        return f"Continual{torch_repr}"
