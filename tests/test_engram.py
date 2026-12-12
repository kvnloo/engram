from __future__ import annotations

import pytest

from engram import (
    CacheStore,
    CartridgeRouter,
    CartridgeSpec,
    GPUBusy,
    HybridLayout,
    HybridState,
    MockBackend,
    PrefixStateCache,
    VerifiedMemoryStore,
    cacheable,
    canonical_action_hash,
    make_keys,
    messages_to_prompt,
    busy_processes,
    require_gpu_free,
    shared_prefix_text,
)


def test_l1a_exact_normalized_and_tier_isolation():
    now = [1000.0]
    store = CacheStore(":memory:", max_bytes=1024, ttl_s=60.0, clock=lambda: now[0])
    msgs_raw = [{"role": "System", "content": "You are terse."}, {"role": "user", "content": "Hello   world"}]
    msgs_norm = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hello world"}]

    ek1, nk1 = make_keys("voltron", "base", "airgap", msgs_raw, None)
    ek2, nk2 = make_keys("voltron", "base", "airgap", msgs_norm, None)
    ek_std, nk_std = make_keys("voltron", "base", "standard", msgs_raw, None)

    assert cacheable(0.0) and not cacheable(0.7) and not cacheable(None)
    assert nk1 == nk2 and ek1 != ek2
    assert nk1 != nk_std

    assert store.put(ek1, nk1, {"text": "ok"}, model_id="voltron", cartridge_id="base", tier="airgap", tokens_saved=42)
    assert store.get(ek1, nk1) == ({"text": "ok"}, "exact")
    assert store.get(ek2, nk2) == ({"text": "ok"}, "normalized")
    assert store.get(ek_std, nk_std) is None  # privacy tier isolated

    now[0] += 61.0
    assert store.get(ek1, nk1) is None  # TTL expired
    store.close()


def test_l1b_exact_boundary_prefix_and_cartridge_isolation():
    layout = HybridLayout()
    pbytes = layout.state_bytes(4)
    cache = PrefixStateCache(layout=layout, budget_bytes=pbytes * 2)

    assert cache.put("voltron", "base", [1, 2, 3, 4], HybridState(4, pbytes))
    assert cache.put("voltron", "code_ple", [1, 2, 3, 4], HybridState(4, pbytes))

    # Exact boundary hit for longer prompt sharing prefix [1, 2, 3, 4]
    hit = cache.get_longest("voltron", "base", [1, 2, 3, 4, 99, 100])
    assert hit is not None and hit[0] == 4

    # Shorter prompt cannot slice conv state
    assert cache.get_longest("voltron", "base", [1, 2, 3]) is None

    # Unregistered cartridge misses cleanly
    assert cache.get_longest("voltron", "aptner_ple", [1, 2, 3, 4, 99]) is None

    # LRU eviction on budget overflow
    assert cache.put("voltron", "math_ple", [7, 8, 9, 10], HybridState(4, pbytes))
    assert cache.evictions == 1


def test_l1c_verified_champions_and_graveyard():
    now = [500.0]
    vm = VerifiedMemoryStore(":memory:", clock=lambda: now[0])

    assert vm.promote_champion("task_1", "code_ple", "pytest_v1", score=0.5, output={"code": "v1"})
    # Lower or equal score does not overwrite immutable incumbent
    assert not vm.promote_champion("task_1", "code_ple", "pytest_v1", score=0.5, output={"code": "v1_dup"})
    assert not vm.promote_champion("task_1", "code_ple", "pytest_v1", score=0.2, output={"code": "worse"})
    # Strictly higher score promotes
    assert vm.promote_champion("task_1", "code_ple", "pytest_v1", score=1.0, output={"code": "v2"})

    champ = vm.get_champion("task_1", "code_ple", "pytest_v1")
    assert champ is not None and champ.score == 1.0 and champ.output == {"code": "v2"}
    assert len(vm.export_champions("code_ple", min_score=0.9)) == 1

    ah = canonical_action_hash("bash", {"cmd": "pytest -k bad"})
    assert vm.is_buried("task_1", "code_ple", ah) is None
    assert vm.bury("task_1", "code_ple", ah, reason="AssertionError") == 1
    assert vm.bury("task_1", "code_ple", ah, reason="AssertionError") == 2
    grave = vm.is_buried("task_1", "code_ple", ah)
    assert grave is not None and grave.hits == 2
    vm.close()


def test_l1d_fail_closed_cartridge_router():
    router = CartridgeRouter(
        [
            CartridgeSpec(
                cartridge_id="aptner_ple",
                verifier_suite="ner_json_span",
                scorer=lambda text, _: 0.95 if "APT" in text else 0.10,
                threshold=0.85,
            ),
            CartridgeSpec(
                cartridge_id="code_ple",
                verifier_suite="pytest_ast",
                scorer=lambda text, _: 0.93 if "def " in text else 0.10,
                threshold=0.85,
            ),
        ],
        tie_margin=0.05,
    )

    d_ner = router.route("Extract APT entities from threat report")
    assert d_ner.cartridge_id == "aptner_ple" and d_ner.ple_enabled and d_ner.verifier_suite == "ner_json_span"

    # Unmatched domain fails closed with PLE disabled (zero cross-domain bleed)
    d_http = router.route("GET /index.html HTTP/1.1 200 OK")
    assert d_http.cartridge_id == "base" and not d_http.ple_enabled

    # Ambiguous overlap fails closed instead of colliding cartridges
    d_mix = router.route("def parse(): # APT report")
    assert d_mix.cartridge_id == "base" and not d_mix.ple_enabled and "ambiguous" in d_mix.reason


def test_mock_backend_reuses_shared_prefix_across_batch():
    prefixes = PrefixStateCache()
    backend = MockBackend()
    msgs = [
        {"role": "system", "content": "You solve unit-tested Python problems cleanly."},
        {"role": "user", "content": "Write fibonacci(n)."},
    ]
    assert messages_to_prompt(msgs).startswith(shared_prefix_text(msgs))
    results = backend.generate_batch(msgs, n=4, temperature=0.8, prefix_cache=prefixes, cartridge_id="code_ple")
    assert len(results) == 4
    assert results[0].prefix_hit_tokens == 0  # first call populates L1-B
    assert all(r.prefix_hit_tokens > 0 for r in results[1:])  # subsequent rollouts hit L1-B
    assert prefixes.hits == 3


def test_gpu_guard_refuses_without_opt_in_or_without_broker(monkeypatch, tmp_path):
    from engram.gate_client import GateClient
    from tests.support import MockGateBroker

    monkeypatch.delenv("ENGRAM_ALLOW_GPU", raising=False)
    monkeypatch.delenv("L1_ALLOW_GPU", raising=False)
    monkeypatch.setenv("ENGRAM_GPU_LOCK", str(tmp_path / "no.lock"))
    dead = GateClient(socket_path=str(tmp_path / "absent.sock"), env={})
    with pytest.raises(GPUBusy):
        require_gpu_free(dead)  # no opt-in

    monkeypatch.setenv("ENGRAM_ALLOW_GPU", "1")
    with pytest.raises(GPUBusy):
        require_gpu_free(dead)  # opted in, but a missing broker is not permission

    with MockGateBroker() as broker:
        client = GateClient(socket_path=broker.path, env={}, clock=broker.clock)
        lease = require_gpu_free(client)
        assert lease.role == "batch"
        with pytest.raises(GPUBusy):
            require_gpu_free(client)  # one outstanding batch lease
    # ps scan is diagnostics only and never grants anything
    assert busy_processes(ps_output="99999 python3 mlx_lm.server --port 8080\n")
