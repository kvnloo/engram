"""Weight-KB (`weight_kb/v1`): pure-stdlib registry, atom file contract and zero-LLM router for hot-swappable LoRA atoms.

Importing this package never imports numpy, mlx, torch or safetensors. The lease-gated runtime lives in
`engram.mlx.weight_kb`.
"""
from .registry import RegistryError, WeightKBRegistry
from .router import TextRAGRetriever, WeightRAGRouter
from .schema import SCHEMA, Matrix, SchemaError

__all__ = ["Matrix", "RegistryError", "SCHEMA", "SchemaError", "TextRAGRetriever", "WeightKBRegistry", "WeightRAGRouter"]
