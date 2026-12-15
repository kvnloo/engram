"""MLX-backed engine. Importing this package never imports `mlx` or `lfm3_mlx`; only `*.load()` does."""
from .bdec_adapter import BDecAdapter, LaneBatchRuntime
from .dec_adapter import DecAdapter
from .engine import GenerateResult, MLXEngine, cartridge_key
from .lfm3_adapter import Lfm3BDecAdapter, Lfm3DecAdapter
from .state import LFM3_V13_LAYER_TYPES, HybridStateLayout, Snapshot, fork, lfm3_v13_layout

__all__ = [
    "BDecAdapter",
    "DecAdapter",
    "GenerateResult",
    "HybridStateLayout",
    "LFM3_V13_LAYER_TYPES",
    "LaneBatchRuntime",
    "Lfm3BDecAdapter",
    "Lfm3DecAdapter",
    "MLXEngine",
    "Snapshot",
    "cartridge_key",
    "fork",
    "lfm3_v13_layout",
]
