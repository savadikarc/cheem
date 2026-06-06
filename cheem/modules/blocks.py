from .attn_proj import CHEEMForAttnProjBlock, attn_proj_backbone_iterator
from .mlp_down import CHEEMForMLPDownBlock, mlp_down_backbone_iterator
from .transformer_block import CHEEMForTransformerBlock, transfomer_block_backbone_iterator
from .mlp import CHEEMForMLPBlock, mlp_backbone_iterator
from .mlp_down_router import RoutedCHEEMForMLPDownBlock, routed_mlp_down_backbone_iterator
from .mlp_down_full import CHEEMForMLPDownBlockFull, mlp_down_full_backbone_iterator

__all__ = [
    "CHEEM_BLOCKS", "CHEEM_ITERATORS"
]

CHEEM_BLOCKS = {
    "attn_proj": CHEEMForAttnProjBlock,
    "mlp_down": CHEEMForMLPDownBlock,
    "transformer_block": CHEEMForTransformerBlock,
    "mlp": CHEEMForMLPBlock,
    "routed_mlp_down": RoutedCHEEMForMLPDownBlock,
    "mlp_down_full": CHEEMForMLPDownBlockFull,
}

CHEEM_ITERATORS = {
    "attn_proj": attn_proj_backbone_iterator,
    "mlp_down": mlp_down_backbone_iterator,
    "transformer_block": transfomer_block_backbone_iterator,
    "mlp": mlp_backbone_iterator,
    "routed_mlp_down": routed_mlp_down_backbone_iterator,
    "mlp_down_full": mlp_down_full_backbone_iterator,
}
