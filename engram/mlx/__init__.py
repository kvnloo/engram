"""MLX-backed engine. Importing this package never imports `mlx`; only DecAdapter.load() does."""
from .dec_adapter import DecAdapter
from .engine import GenerateResult, MLXEngine, cartridge_key
from .state import HybridStateLayout, Snapshot, fork

__all__ = ["DecAdapter", "GenerateResult", "HybridStateLayout", "MLXEngine", "Snapshot", "cartridge_key", "fork"]
