# engram — AGENTS.md

## Scope & Boundaries (`z0` `L2S`)
- `engram` owns local shared L1 caching and fail-closed cartridge routing for SLMs:
  - `L1-A` (`engram/cache_store.py`): exact + normalized `temperature==0` response cache
  - `L1-B` (`engram/prefix_cache.py`): exact-boundary hybrid ShortConv + KV prefix state cache
  - `L1-C` (`engram/verified_store.py`): shared verified champions + failed-call graveyard
  - `L1-D` (`engram/cartridge_router.py`): fail-closed `(cartridge_id, verifier_suite, ple_enabled)` routing
  - `engram/backends.py` & `engram/gpu_guard.py`: backend adapters + zero-contention GPU guard
- **Keep core pure Python stdlib** (no required third-party packages; `mlx` / `transformers` stay lazy behind `require_gpu_free()`).
- **Hygiene:** Never commit local machine paths, credentials, personal traces, or competition datasets.

## Verification
```bash
pytest -q
```
All tests must run offline on CPU without touching any GPU (`ENGRAM_ALLOW_GPU` unset).
