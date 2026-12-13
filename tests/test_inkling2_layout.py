"""Tests for Thinking Machines Inkling-2-Mini looped hybrid layout in engram."""

from __future__ import annotations

import unittest

from engram import INKLING2_MINI_LAYOUT, HybridLayout, HybridState, PrefixStateCache, ResidencyManager, ResidencyRefused, StateLayoutManifest
from engram.mlx.state import HybridStateLayout
from engram.prefix_cache import GiB


class Inkling2LayoutTests(unittest.TestCase):
    def test_inkling2_mini_unrolled_visits_and_byte_accounting(self):
        lay = INKLING2_MINI_LAYOUT
        self.assertEqual(len(lay.layer_types), 48)
        self.assertEqual(sum(1 for t in lay.layer_types if t == "conv+sliding_attention"), 40)
        self.assertEqual(sum(1 for t in lay.layer_types if t == "conv+full_attention"), 8)
        self.assertEqual(lay.hidden_size, 2304)
        self.assertEqual(lay.num_kv_heads, 8)
        self.assertEqual(lay.head_dim, 128)
        self.assertEqual(lay.sliding_window, 1024)
        self.assertEqual(lay.conv_L_cache, 4)
        self.assertEqual(lay.conv_dtype_bytes, 4)
        self.assertEqual(lay.conv_width_channels, 6656)

        # Exact byte parity between PrefixStateCache layout and MLX HybridStateLayout
        hs = HybridStateLayout(lay)
        expected_conv = 48 * 3 * 6656 * 4  # 3,833,856 B (~3.66 MiB)
        self.assertEqual(hs.conv_bytes(), expected_conv)
        for ctx in (1, 256, 1024, 4096, 8192):
            expected_kv = (40 * min(ctx, 1024) + 8 * ctx) * (2 * 8 * 128 * 2)
            self.assertEqual(hs.kv_bytes(ctx), expected_kv)
            self.assertEqual(hs.stream_bytes(ctx), expected_conv + expected_kv)
            self.assertEqual(lay.state_bytes(ctx), hs.stream_bytes(ctx))

    def test_from_config_handles_nested_hf_inkling2_and_preserves_lfm3_signature(self):
        lfm3_default = HybridLayout()
        # Signature for default LFM3 layout must never drift or collide with Inkling-2-Mini
        self.assertNotEqual(lfm3_default.signature(), INKLING2_MINI_LAYOUT.signature())

        hf_cfg = {
            "model_type": "inkling2_loop",
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "sliding_window_size": 1024,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
            },
        }
        parsed = HybridLayout.from_config(hf_cfg)
        self.assertEqual(parsed, INKLING2_MINI_LAYOUT)
        self.assertEqual(parsed.signature(), INKLING2_MINI_LAYOUT.signature())

        # Non-looped Inkling-2-Small (no loop_config) produces 1 visit per layer
        small = HybridLayout.from_inkling2_config(
            {
                "num_hidden_layers": 12,
                "hidden_size": 1024,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "sliding_window_size": 512,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10],
            }
        )
        self.assertEqual(len(small.layer_types), 12)
        self.assertEqual(sum(1 for t in small.layer_types if t == "conv+full_attention"), 2)

        with self.assertRaises(ValueError):
            HybridLayout.from_inkling2_config(
                {
                    "num_hidden_layers": 12,
                    "hidden_size": 1024,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "loop_config": {"core_start": 8, "core_end": 4, "num_passes": 2},
                }
            )

    def test_prefix_cache_fork_and_residency_admission_for_inkling2(self):
        lay = INKLING2_MINI_LAYOUT
        hs = HybridStateLayout(lay)
        cache = PrefixStateCache(lay, budget_bytes=2 * GiB)
        ids = list(range(64))
        snap = HybridState(
            n_tokens=64,
            nbytes=lay.state_bytes(64),
            conv={0: [[1.0, 2.0], [3.0, 4.0]]},
            kv={5: ([0.1] * 64, [0.2] * 64)},
        )
        self.assertTrue(cache.put("inkling2-mini", "default", ids, snap, scope="pol/private"))
        hit = cache.get_longest("inkling2-mini", "default", ids + [99, 100], scope="pol/private")
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], 64)
        self.assertIsNone(cache.get_longest("inkling2-mini", "default", ids, scope="pol/public"))

        # Residency admission enforces 18 GiB ceiling fail-closed
        manifest = StateLayoutManifest(
            w_dense=int(6.0 * GiB),
            w_ple=0,
            prefix_cache=2 * GiB,
            spec_rollback=512 * 1024 ** 2,
            arenas=1 * GiB,
            reserve=1 * GiB,
        )
        mgr = ResidencyManager(manifest, hs)
        with cache.fork(snap, 2, residency=mgr, context_len=1024) as fs:
            self.assertEqual(len(fs.children), 2)
            self.assertEqual(mgr.reserved_bytes, 2 * hs.stream_bytes(1024))
        self.assertEqual(mgr.reserved_bytes, 0)
        with self.assertRaises(ResidencyRefused):
            cache.fork(snap, 100, residency=mgr, context_len=8192)
        self.assertEqual(mgr.reserved_bytes, 0)


if __name__ == "__main__":
    unittest.main()
