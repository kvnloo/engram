# engram — AGENTS.md

## Scope & Boundaries (`z0` `L2S`)
- `engram` owns local shared L1 caching and fail-closed cartridge routing for SLMs:
  - `L1-A` (`engram/cache_store.py`): exact + normalized `temperature==0` response cache
  - `L1-B` (`engram/prefix_cache.py`): exact-boundary hybrid ShortConv + KV prefix state cache
  - `L1-C` (`engram/verified_store.py`): shared verified champions + failed-call graveyard
  - `L1-D` (`engram/cartridge_router.py`): fail-closed `(cartridge_id, verifier_suite, ple_enabled)` routing
  - `engram/backends.py` & `engram/gpu_guard.py`: backend adapters + broker-lease GPU guard
  - `engram/gate_client.py`: `llm_gate` broker client (wire contract; `tests/support.py::MockGateBroker` is the executable reference)
  - `engram/types.py`, `engram/trace_sink.py`: Trace Zero receipts; z0id owns accounting, engram only reports
  - `engram/residency.py`, `engram/mlx/`: 18 GiB residency admission and the lease-gated MLX engine
- **Keep core pure Python stdlib** (no required third-party packages; `mlx` / `transformers` stay lazy, imported only inside `engram/mlx/` after a granted lease).
- **Hygiene:** Never commit local machine paths, credentials, personal traces, or competition datasets.

## Verification
```bash
pytest -q
```
Both `pytest -q` and `python3 -m unittest discover` must be green. Never load the real model in tests; live GPU checks go through `benchmarks/dec_parity.py` only. All tests must run offline on CPU without touching any GPU (`ENGRAM_ALLOW_GPU` unset).
