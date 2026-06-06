from copy import deepcopy
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final

from timm.layers import Mlp, DropPath, use_fused_attn
from timm.models.vision_transformer import LayerScale, Attention
from timm.layers.helpers import to_2tuple

from .continual_utils import ContinualModule
from .primitives import Primitive


class CHEEMForMlp(nn.Module, ContinualModule):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks

    NOTE: When use_conv=True, expects 2D NCHW tensors, otherwise N*C expected.
    """
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            use_conv=False,
    ):
        nn.Module.__init__(self)
        ContinualModule.__init__(self)
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)
        linear_layer = partial(nn.Conv2d, kernel_size=1) if use_conv else nn.Linear

        self.fc1 = linear_layer(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = linear_layer(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    @property
    def out_dim(self):
        return self.fc2.out_features
    
    def add_expert(self, expert_id: str, expert_fc1: nn.Module, expert_fc2: nn.Module):
        self.experts[expert_id] = nn.ModuleDict({"fc1": expert_fc1, "fc2": expert_fc2})

    def associate_task(self, expert_id, task):
        self.experts[expert_id]["fc1"].associate_task(task)
        self.experts[expert_id]["fc2"].associate_task(task)
    
    def add_expert_from_config(self, expert_id, config):
        expert_fc1 = Primitive.from_config(self.fc1, config)
        expert_fc2 = Primitive.from_config(self.fc2, config)
        self.add_expert(expert_id, expert_fc1, expert_fc2)
    
    @property
    def config(self):
        return {expert_id: expert["fc1"].config for expert_id, expert in self.experts.items()}
    
    def unfreeze(self, expert_id):
        self.requires_grad_(False)
        expert = self.experts[expert_id]
        if len(expert["fc1"].associated_tasks) == 1:
            # Only enable training when the expert is associated with a single task
            self.experts[expert_id].requires_grad_(True)

    def expert_forward(self, expert_id, expert_input, expert_output, mlp_layer):
        expert = self.experts[expert_id][mlp_layer]
        primitive = expert.primitive
        if primitive == "identity":
            # Base layer
            base_out = self.fc1(expert_input) if mlp_layer == "fc1" else self.fc2(expert_input)
            expert_output = expert(expert_input, base_out)
        elif primitive == "new":
            expert_output = expert(expert_input, expert_output)
        elif primitive in ["reuse", "adapt"]:
            parent_expert_id = expert.parent_expert_id
            parent_expert_output = self.expert_forward(parent_expert_id, expert_input, expert_output, mlp_layer)
            expert_output = expert(expert_input, parent_expert_output)

        return expert_output
    
    def mlp_forward(self, x, expert_id=None):
        x = self.expert_forward(expert_id, x, None, "fc1")
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.expert_forward(expert_id, x, None, "fc2")
        x = self.drop2(x)
        return x

    def forward(self, x, expert_id=None):
        expert = self.experts[expert_id]["fc1"]
        primitive = expert.primitive
        if primitive == "skip":
            expert_output = expert(x, None)
        else:
            expert_output = self.mlp_forward(x, expert_id)

        return expert_output
    

class CHEEMForMLPBlock(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: float = None,
            drop_path: float = 0.,
            act_layer = nn.GELU,
            norm_layer = nn.LayerNorm,
            mlp_layer = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = CHEEMForMlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            bias=proj_bias,
            drop=proj_drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

def mlp_backbone_iterator(backbone):
    for block in backbone.blocks:
        yield ("mlp", block.mlp)
