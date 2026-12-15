"""engram — shared L1 response, hybrid prefix-state, verified-memory, and cartridge-routed cache for SLMs."""
from .backends import Backend, GenResult, MockBackend, VoltronMLXBackend, messages_to_prompt, shared_prefix_text
from .cache_store import TIERS, CacheStore, cacheable, make_keys, normalize_messages, raw_messages, tools_sha256
from .cartridge_router import CartridgeRouter, CartridgeSpec, RouteDecision
from .gate_client import FORBIDDEN_ENV, GateClient, GateRefused, Lease
from .gpu_guard import GPUBusy, busy_processes, gpu_opt_in, require_gpu_free
from .prefix_cache import (
    INKLING2_MINI_LAYOUT,
    ForkParityError,
    ForkSet,
    HybridLayout,
    HybridState,
    PrefillCostModel,
    PrefixStateCache,
    fork_state,
    prefix_hash,
    state_digest,
)
from .retirement import RetirementDecision, ScopedExactCache, ScopeRefused, resolve_retirement
from .scheduler import BatchShape, KVPartitionRefused, Scheduler, SchedulerLimits
from .z0_contract import PartitionKey, RetirementReceipt, RetirementRequest
from .residency import ResidencyManager, ResidencyRefused, StateLayoutManifest
from .trace_sink import JsonlTraceSink, MemoryTraceSink, TraceIntegrityError, TraceWriter, parse_bundle, read_bundle
from .types import TraceBundle, TraceEvent, TraceStage
from .verified_store import ChampionRecord, GraveyardRecord, VerifiedMemoryStore, canonical_action_hash

__all__ = [
    "ForkParityError", "ForkSet", "fork_state", "state_digest", "RetirementDecision", "ScopedExactCache", "ScopeRefused",
    "resolve_retirement", "BatchShape", "KVPartitionRefused", "Scheduler", "SchedulerLimits", "PartitionKey",
    "RetirementReceipt", "RetirementRequest",
    "FORBIDDEN_ENV",
    "GateClient",
    "GateRefused",
    "Lease",
    "ResidencyManager",
    "ResidencyRefused",
    "StateLayoutManifest",
    "JsonlTraceSink",
    "MemoryTraceSink",
    "TraceIntegrityError",
    "TraceWriter",
    "parse_bundle",
    "read_bundle",
    "TraceBundle",
    "TraceEvent",
    "TraceStage",
    "Backend",
    "CacheStore",
    "CartridgeRouter",
    "CartridgeSpec",
    "ChampionRecord",
    "GPUBusy",
    "GenResult",
    "GraveyardRecord",
    "HybridLayout",
    "HybridState",
    "INKLING2_MINI_LAYOUT",
    "MockBackend",
    "PrefillCostModel",
    "PrefixStateCache",
    "RouteDecision",
    "TIERS",
    "VerifiedMemoryStore",
    "VoltronMLXBackend",
    "busy_processes",
    "cacheable",
    "canonical_action_hash",
    "gpu_opt_in",
    "make_keys",
    "messages_to_prompt",
    "normalize_messages",
    "prefix_hash",
    "raw_messages",
    "require_gpu_free",
    "shared_prefix_text",
    "tools_sha256",
]
