# engram — AGENTS.md

## Scope & Boundaries (`z0` `L2S`)
- `engram` owns local shared L1 caching, inference governance, and fail-closed cartridge routing for SLMs:
  - `L1-A` (`engram/cache_store.py`): exact + normalized `temperature==0` response cache
  - `L1-B` (`engram/prefix_cache.py`): exact-boundary hybrid ShortConv + KV prefix state cache (incl. `INKLING2_MINI_LAYOUT`)
  - `L1-C` (`engram/verified_store.py`): shared verified champions + failed-call graveyard
  - `L1-D` (`engram/cartridge_router.py`): fail-closed `(cartridge_id, verifier_suite, ple_enabled)` routing
  - `L1-D` Weight-KB (`engram/weight_kb/`, `engram/mlx/weight_kb.py`): pure-stdlib `weight_kb/v1` atom registry + router; the MLX hot-swap/revocation adapter stays lazy and lease-gated
  - `engram/backends.py` & `engram/gpu_guard.py`: backend adapters + broker-lease GPU guard
  - `engram/gate_client.py`: `llm_gate` broker client (wire contract; `tests/support.py::MockGateBroker` is the executable reference)
  - `engram/types.py`, `engram/trace_sink.py`: Trace Zero receipts; external accounting owns settlement, engram only reports
  - `engram/residency.py`, `engram/mlx/`: 18 GiB residency admission and the lease-gated MLX engine (delegates LFM3 kernels lazily to standalone `kvnloo/lfm3-mlx` via `Lfm3DecAdapter` / `Lfm3BDecAdapter`)
  - `engram/govern/`: pure-stdlib, dataset-free deterministic inference governance (`gatecheck`, `verify_gate`, `tool_guard`, `repair_loop`, `closure`, `consensus`, `isolated`) wired to `L1-C` `VerifiedMemoryStore`
  - `engram/swarm/`: classical candidate-graph selectors (`selectors.py`), typed race boundary orchestration (`orchestrator.py`), and optional `kvnloo/octave` adapter
  - `engram/z0_contract.py`: frozen versioned JSON contract with `kvnloo/z0intelligence` (`PartitionKey`, request, receipt); imports nothing else from engram
  - `engram/retirement.py`: deterministic 4-stage cascade (L1_A, L1_C, L1_D, L1_B); hard partition scope, estimates only
  - `engram/scheduler.py`, `engram/mlx/{bdec,spec,lfm3}_adapter.py`: lease-gated micro-batch scheduler (p99 <= 3.5 ms, 3 GiB KV cap); spec decode is opt-in per cohort and never for `code`
  - `engram/octave_bridge.py`: optional `kvnloo/octave` target adapter (lazy import; `OCTAVE_REPO` or `PYTHONPATH`); simulation only, never touches a GPU
- **Not here:** Model-specific MLX/Metal 4 kernels (`kvnloo/lfm3-mlx`), multi-timescale optimization loops (`kvnloo/octave`), evaluation datasets, raw traces, or cloud runners (`kvnloo/z0evals`), model weights, personal policy (`kvnloo/z0intelligence`), or host daemons.
- **Keep core pure Python stdlib** (no required third-party packages; `mlx` / `lfm3_mlx` / `transformers` stay lazy, imported only inside `engram/mlx/` after a granted lease).
- **Hygiene:** Never commit local machine paths, credentials, personal traces, private-repo references, or competition datasets. `tests/test_hygiene.py` must stay green.

## Verification
```bash
python3 -m unittest discover -v
pytest -q
```
Both `pytest -q` and `python3 -m unittest discover` must be green. Never load the real model in tests; live GPU checks go through `benchmarks/dec_parity.py` only. All tests must run offline on CPU without touching any GPU (`ENGRAM_ALLOW_GPU` unset).
