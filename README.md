# engram

Shared L1 response, hybrid prefix-state, verified-outcome, and cartridge-routed cache for local SLMs.

`engram` is a zero-dependency (Python stdlib) L1 memory tier sitting in front of local MLX/CUDA small language models (hybrid conv+attention architectures such as LFM2/LFM3/Voltron, CyberPrime, and dense/MoE SLMs) and frontier fallbacks.

## Four-Tier L1 Architecture

| Tier | Module | What It Stores | Key Invariant |
|---|---|---|---|
| **L1-A** | `engram/cache_store.py` | Exact + normalized deterministic (`temperature == 0`) responses (SQLite WAL, TTL + LRU byte cap) | Isolated by `(model_id, cartridge_id, privacy_tier, tools_sha256)`; never mixes `airgap` and `standard` tiers. |
| **L1-B** | `engram/prefix_cache.py` | Exact-boundary `HybridState` snapshots (`ShortConv` rolling `[B, K-1, D]` state + sliding/full attention KV, byte-budgeted LRU) | Exact token-boundary hashing: conv rolling states cannot be sliced shorter, so append-only prefixes unlock zero-prefill batched rollouts. |
| **L1-C** | `engram/verified_store.py` | Shared verifier-certified **`champions`** (winning outputs/trajectories + distillation export) and **`graveyard`** (failed `(tool, args)` / dead candidate hashes) | Parallel `B=8..64` rollouts never repeat verified-dead calls and continuously harvest clean verified trajectories. |
| **L1-D** | `engram/cartridge_router.py` | Fail-closed `CartridgeRouter` mapping requests to `(cartridge_id, verifier_suite, ple_enabled)` | Defaults closed to `base` (`ple_enabled=False`) on ambiguity so specialist PLE cartridges never bleed into off-domain tasks. |

Also included:
- `engram/backends.py`: `Backend` protocol, deterministic `MockBackend` (CPU-only tests), and `VoltronMLXBackend` adapter (loaded strictly behind `ENGRAM_MLX_SRC` / `VOLTRON_MLX_SRC` and `gpu_guard`).
- `engram/gpu_guard.py`: Zero-GPU-contention opt-in guard (`ENGRAM_ALLOW_GPU=1` or `L1_ALLOW_GPU=1` + sibling GPU process & lock checks).

## Boundary (`z0` Layer `L2S`)

- **Owns:** Local L1 response caching (`L1-A`), hybrid conv/KV prefix state caching (`L1-B`), shared verified champion/graveyard memory (`L1-C`), fail-closed cartridge/check routing (`L1-D`), and backend adapters.
- **Not here:** Public literature retrieval (`stoa`), personal policy/context resolution (`z0intelligence`), user corrections memory (`glide`), machine launchd/GPU arbitration daemon (`home`), or benchmark/competition datasets (strictly dataset-free).

## Quickstart

```bash
pytest -q
```

```python
from engram import (
    CacheStore,
    CartridgeRouter,
    MockBackend,
    PrefixStateCache,
    VerifiedMemoryStore,
    make_keys,
)

store = CacheStore(":memory:")
prefixes = PrefixStateCache()
verified = VerifiedMemoryStore(":memory:")
router = CartridgeRouter()
backend = MockBackend()
```
