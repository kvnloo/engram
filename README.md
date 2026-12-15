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
| **L1-D** (Weight-KB) | `engram/weight_kb/`, `engram/mlx/weight_kb.py` | Pure-stdlib `weight_kb/v1` registry (bf16 safetensors LoRA atoms, SHA-256 fail-closed, atomic add/swap/compose/revoke/consolidate) + hybrid BM25 router that abstains and never selects superseded atoms | Hot-swap and exact zero-buffer revocation of knowledge atoms with no trunk changes; the MLX adapter imports `mlx` only after a granted lease (`LFM3_MLX_DIR` or an explicit arg locates `lfm3_mlx`). |

Also included:
- `engram/backends.py`: `Backend` protocol, deterministic `MockBackend` (CPU-only tests), and `VoltronMLXBackend` adapter (loaded strictly behind `ENGRAM_MLX_SRC` / `VOLTRON_MLX_SRC` and `gpu_guard`).
- `engram/gpu_guard.py`: GPU opt-in guard (`ENGRAM_ALLOW_GPU=1` or `L1_ALLOW_GPU=1`) that now requires a broker lease; `ps` grepping is diagnostics only.
- `engram/gate_client.py`: AF_UNIX JSON-line client for home's `llm_gate` broker (acquire/renew/release/revoke/status/ping). Fails closed on a missing socket, unreachable broker, malformed reply, `req_id` mismatch, non-`grant` verdict, batch lease outside tier `ADMIT`, or `MLX_DSPARK_FORCE_SMALL_M`.
- `engram/types.py` + `engram/trace_sink.py`: Trace Zero receipts (`engram.trace.v1`): frozen `TraceEvent`/`TraceBundle`, hash-chained JSONL with an atomic finalize marker. engram only reports; z0id ingests and does the accounting.
- `engram/residency.py`: 18 GiB `M_total` admission (`StateLayoutManifest`, `ResidencyManager`); refuses a batch whose KV+conv state does not fit.
- `engram/mlx/`: `MLXEngine` (residency -> lease -> lazy runtime -> prefix lookup -> quantum-bounded decode that re-validates the lease), `HybridStateLayout` (including `lfm3_v13_layout()` for PLE-free LFM3), `DecAdapter`, and `Lfm3DecAdapter` / `Lfm3BDecAdapter` delegating lazily to standalone `kvnloo/lfm3-mlx`. `mlx` is never imported at module level.
- `engram/govern/`: pure-stdlib, zero-leakage deterministic inference governance (`gatecheck` deliverable floor + monotone `Snapshot`, `verify_gate` sandboxed public-example execution, `tool_guard` runtime failure classifier + zero-token autofixes, and `repair_loop` bounded repair wired to `L1-C` `VerifiedMemoryStore` champions + graveyard).

## Boundary (`z0` Layer `L2S`)

- **Owns:** Local L1 response caching (`L1-A`), hybrid conv/KV prefix state caching (`L1-B`), shared verified champion/graveyard memory (`L1-C`), fail-closed cartridge/check routing (`L1-D`), generic inference governance (`engram/govern/`), and lease-gated runtime adapters (`engram/mlx/`).
- **Not here:** Model-specific MLX/Metal 4 kernels (`kvnloo/lfm3-mlx`), multi-timescale search (`kvnloo/octave`), public literature retrieval (`stoa`), personal policy/context resolution (`z0intelligence`), user corrections memory (`glide`), machine launchd/GPU arbitration daemon (`home`), or benchmark/competition datasets, traces, and cloud runners (`z0-hillclimb` / `z0evals`).

## Quickstart

```bash
pytest -q                      # or: python3 -m unittest discover
Z0ID_REPO=<z0id checkout> python3 -m unittest tests.test_golden20_e2e   # also ingest through z0id
```

Live GPU parity/throughput (never in CI; refuses unless swap is low and the broker grants a batch lease):

```bash
ENGRAM_ALLOW_GPU=1 ENGRAM_MLX_SRC=<voltron_mlx_fast>/src python3 benchmarks/dec_parity.py --out /tmp/engram_dec_parity.json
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
