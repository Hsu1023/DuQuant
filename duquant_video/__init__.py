"""DuQuant W4A4 reference implementation for MiniMax H3 and Wan2.2 video projections."""
from .experts import install_expert
from .linear import Config, Int4Linear
from .shards import ShardedInt4Linear, convert_shards

__all__ = ["Config", "Int4Linear", "install_expert", "ShardedInt4Linear", "convert_shards"]
