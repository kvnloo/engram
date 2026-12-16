# engram

[![CI](https://github.com/kvnloo/engram/actions/workflows/ci.yml/badge.svg)](https://github.com/kvnloo/engram/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Shared L1 response, hybrid prefix-state, verified-memory, and cartridge-routed cache for local SLMs.

`engram` is a **zero-dependency** (pure Python stdlib) L1 memory and governance tier sitting in front of local MLX/CUDA small language models — including hybrid conv+attention architectures (LFM2/LFM3, looped hybrid layouts, dense/MoE SLMs) — and frontier fallbacks.

## Four-Tier L1 Architecture

| Tier | Module | What It Stores | Key Invariant |
|---|---|---|---|
| **L1-A** | `engram/cache_store.py` | Exact + normalized deterministic (`temperature == 0`) responses (SQLite WAL, TTL + LRU byte cap) | Isolated by `(model_id, cartridge_id, privacy_tier, tools_sha256)`; never mixes `airgap` and `standard` tiers. |
| **L1-B** | `engram/prefix_cache.py` | Exact-boundary `HybridState` snapshots (`ShortConv` rolling `[B, K-1, D]` state + sliding/full attention KV, incl. `INKLING2_MINI_LAYOUT` looped hybrid layout) | Exact token-boundary hashing + fork parity: conv rolling states cannot be sliced shorter, so append-only prefixes unlock zero-prefill batched rollouts. |
| **L1-C** | `engram/verified_store.py` | Shared verifier-certified **`champions`** (winning outputs/trajectories + distillation export) and **`graveyard`** (failed `(tool, args)` / dead candidate hashes) | Parallel `B=8..64` rollouts never repeat verified-dead calls and continuously harvest clean verified trajectories. |
| **L1-D** | `engram/cartridge_router.py` | Fail-closed `CartridgeRouter` mapping requests to `(cartridge_id, verifier_suite, ple_enabled)` | Defaults closed to `base` (`ple_enabled=False`) on ambiguity so specialist cartridges never bleed into off-domain tasks. |
| **L1-D (Weight-KB)** | `engram/weight_kb/`, `engram/mlx/weight_kb.py` | Pure-stdlib `weight_kb/v1` registry (bf16 safetensors LoRA atoms, SHA-256 fail-closed, atomic add/swap/compose/revoke/consolidate) + hybrid BM25 router | Hot-swap and exact zero-buffer revocation of knowledge atoms with no trunk changes; MLX adapter imports `mlx` lazily only after a granted lease (`LFM3_MLX_DIR`). |

## Additional Modules

- **`engram/govern/`**: Pure-stdlib, dataset-free deterministic inference governance — `gatecheck` (deliverable floor + monotone `Snapshot`), `verify_gate` (sandboxed public-example execution), `tool_guard` (runtime failure classifier + zero-token autofixes), `repair_loop` (bounded repair wired to `L1-C` champions + graveyard), `closure`, `consensus`, and `isolated`.
- **`engram/retirement.py` & `engram/z0_contract.py`**: Deterministic 4-stage retirement cascade (`L1-A` → `L1-C` → `L1-D` → `L1-B`) with hard `PartitionKey` scope isolation and frozen versioned JSON request/receipt contracts.
- **`engram/scheduler.py` & `engram/residency.py`**: Lease-gated micro-batch scheduler (KV cap + `BatchShape`) and 18 GiB `ResidencyManager` admission control (`StateLayoutManifest`).
- **`engram/swarm/`**: Classical graph selectors (`selectors.py`), typed race boundary orchestration (`orchestrator.py`), and optional `kvnloo/octave` adapter (`octave_adapter.py`).
- **`engram/gate_client.py` & `engram/gpu_guard.py`**: Fail-closed AF_UNIX JSON-line lease client (`llm_gate` wire contract) and broker-gated GPU opt-in (`ENGRAM_ALLOW_GPU=1`).
- **`engram/mlx/`**: Lazy, lease-gated `MLXEngine`, `HybridStateLayout`, `DecAdapter`, `BDecAdapter`, `SpecAdapter`, and `Lfm3DecAdapter` / `Lfm3BDecAdapter` delegating to [`kvnloo/lfm3-mlx`](https://github.com/kvnloo/lfm3-mlx). `mlx` is never imported at module level.
- **`engram/types.py` & `engram/trace_sink.py`**: Hash-chained append-only Trace Zero receipts (`engram.trace.v1`) with atomic finalize markers for offline tamper/truncation verification.
- **`engram/octave_bridge.py`**: Optional [`kvnloo/octave`](https://github.com/kvnloo/octave) simulation adapter (lazy import; never touches a GPU).

## Boundary (`z0` Layer `L2S`)

- **Owns:** Local L1 response caching (`L1-A`), hybrid conv/KV prefix state caching (`L1-B`), shared verified champion/graveyard memory (`L1-C`), fail-closed cartridge & Weight-KB routing (`L1-D`), generic inference governance (`engram/govern/`), retirement/scheduling/swarm control, and lease-gated runtime adapters (`engram/mlx/`).
- **Not here:** Model-specific MLX/Metal 4 kernels ([`kvnloo/lfm3-mlx`](https://github.com/kvnloo/lfm3-mlx)), multi-timescale search ([`kvnloo/octave`](https://github.com/kvnloo/octave)), personal policy/context resolution ([`kvnloo/z0intelligence`](https://github.com/kvnloo/z0intelligence)), user corrections memory ([`kvnloo/glide`](https://github.com/kvnloo/glide)), host GPU arbitration daemons, or evaluation datasets, raw traces, and cloud runners ([`kvnloo/z0evals`](https://github.com/kvnloo/z0evals)).

## Install & Test

```bash
git clone https://github.com/kvnloo/engram.git
cd engram
pip install -e ".[dev]"

# Full offline CPU test suite (zero GPU required, runs in ~2s)
python3 -m unittest discover -v
pytest -q
```

## Quickstart

```python
from engram import (
    CacheStore,
    CartridgeRouter,
    MockBackend,
    PrefixStateCache,
    VerifiedMemoryStore,
    canonical_action_hash,
    make_keys,
)

# L1-A: deterministic response cache (SQLite WAL)
store = CacheStore(":memory:")
msgs = [{"role": "user", "content": "summarize L1 prefix caching"}]
ekey, nkey = make_keys("local-slm-q4", "base", "standard", msgs, tools=None)
store.put(ekey, nkey, {"text": "exact-boundary conv+KV snapshots"}, model_id="local-slm-q4", cartridge_id="base", tier="standard", tokens_saved=42)
hit, match_kind = store.get(ekey, nkey)
assert hit["text"] == "exact-boundary conv+KV snapshots"

# L1-B, L1-C, L1-D: prefix state, verified champions/graveyard, fail-closed router
prefixes = PrefixStateCache()
verified = VerifiedMemoryStore(":memory:")
bad_hash = canonical_action_hash("shell", {"cmd": "broken_probe"})
verified.bury("task-1", "base", bad_hash, reason="nonzero_exit")
assert verified.is_buried("task-1", "base", bad_hash) is not None

router = CartridgeRouter()
decision = router.route("general question")
assert decision.cartridge_id == "base" and not decision.ple_enabled

backend = MockBackend()
```

### Guarded Live GPU Benchmark (Apple Silicon / MLX)

Never runs in CI; refuses unless host swap is low and the local `llm_gate` broker grants a batch lease:

```bash
ENGRAM_ALLOW_GPU=1 ENGRAM_MLX_SRC=<mlx-runtime>/src python3 benchmarks/dec_parity.py --out /tmp/engram_dec_parity.json
```
