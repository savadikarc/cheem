from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final

from timm.layers import Mlp, DropPath, use_fused_attn
from timm.models.vision_transformer import LayerScale

from .continual_utils import ContinualModule
from .primitives import Primitive


class CHEEMForProjAttention(nn.Module, ContinualModule):
    fast_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer = nn.LayerNorm,
    ):
        nn.Module.__init__(self)
        ContinualModule.__init__(self)
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
    
    @property
    def out_dim(self):
        return self.proj.out_features

    def add_expert_from_config(self, expert_id, config):
        expert = Primitive.from_config(self.proj, config)
        self.add_expert(expert_id, expert)

    def expert_forward(self, expert_id, expert_input, expert_output):
        expert = self.experts[expert_id]
        primitive = expert.primitive
        if primitive == "identity":
            # Base layer
            expert_output = expert(expert_input, self.proj(expert_input))
        elif primitive == "new":
            expert_output = expert(expert_input, expert_output)
        elif primitive in ["reuse", "adapt"]:
            parent_expert_id = expert.parent_expert_id
            parent_expert_output = self.expert_forward(parent_expert_id, expert_input, expert_output)
            expert_output = expert(expert_input, parent_expert_output)

        return expert_output

    def attn_forward(self, x: torch.Tensor, expert_id=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.expert_forward(expert_id, x, None)
        
        x = self.proj_drop(x)
        return x

    def forward(self, x: torch.Tensor, expert_id=None) -> torch.Tensor:
        expert = self.experts[expert_id]
        primitive = expert.primitive
        if primitive == "skip":
            expert_output = expert(x, None)
        else:
            expert_output = self.attn_forward(x, expert_id)

        return expert_output
    

class CHEEMForAttnProjBlock(nn.Module):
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
        self.attn = CHEEMForProjAttention(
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
        self.mlp = mlp_layer(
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

def attn_proj_backbone_iterator(backbone):
    for block in backbone.blocks:
        yield ("attn_proj", block.attn)
