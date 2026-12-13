"""CPU-only tests for `engram.mlx.lfm3_adapter` and PLE-free LFM3 state layout (zero mlx imports)."""
from __future__ import annotations

import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from engram.gate_client import Lease
from engram.mlx import BDecAdapter, Lfm3BDecAdapter, Lfm3DecAdapter, lfm3_v13_layout

ROOT = Path(__file__).resolve().parent.parent


def _batch_lease() -> Lease:
    return Lease(
        lease_id="lease-test",
        epoch=1,
        role="batch",
        owner_id="test-owner",
        pressure_tier="ADMIT",
        expires_at=9999999999.0,
        quantum_ms=0.0,
    )


class _FakeDec13:
    def __init__(self, snap_dir: str):
        self.snap_dir = snap_dir
        self._state = {"n": 0}
        self.bound = None

    @classmethod
    def load(cls, lease, *, snap_dir: str, **_kw):
        return cls(snap_dir)

    def start(self, ids):
        self._state = {"n": len(ids)}
        return 42

    def step(self, tok):
        self._state["n"] += 1
        return tok + 1

    def bind(self, cartridge_set, epoch):
        self.bound = (cartridge_set, epoch)

    def snapshot(self):
        return dict(self._state)

    def restore(self, payload):
        self._state = dict(payload)


class _FakeBDec13:
    def __init__(self, snap_dir: str):
        self.snap_dir = snap_dir
        self._snaps = {}

    @classmethod
    def load(cls, lease, *, snap_dir: str, **_kw):
        return cls(snap_dir)

    def start(self, prompts):
        return {lane: 100 + len(ids) for lane, ids in prompts.items()}

    def step(self, tokens):
        return {lane: tok + 1 for lane, tok in tokens.items()}

    def snapshot(self, lane):
        return {"lane": lane}

    def restore(self, lane, payload):
        self._snaps[lane] = payload


class Lfm3AdapterTests(unittest.TestCase):
    def test_importing_engram_and_mlx_never_imports_mlx_or_lfm3(self):
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys;sys.path.insert(0,{str(ROOT)!r});import engram,engram.mlx,engram.govern;"
                "print('mlx' in sys.modules, 'lfm3_mlx' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        self.assertEqual(out.stdout.strip(), "False False")

    def test_lfm3_v13_layout_exact_ple_free_math(self):
        lay = lfm3_v13_layout()
        self.assertEqual(len(lay.layout.layer_types), 24)
        self.assertEqual(lay.conv_bytes(), 13 * 6 * 2048 * 2)
        self.assertEqual(lay.kv_bytes(1000), 2 * 4 * 128 * 2 * (6 * 1000 + 5 * 256))
        self.assertEqual(lay.batch_bytes(64, 1000), 64 * (lay.conv_bytes() + lay.kv_bytes(1000)))

    def test_lease_and_quant_guards_fail_closed(self):
        with self.assertRaises(PermissionError):
            Lfm3DecAdapter.load(None, snap_dir="/tmp/snap")  # type: ignore[arg-type]
        with self.assertRaises(PermissionError):
            Lfm3BDecAdapter.load(None, snap_dir="/tmp/snap")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Lfm3DecAdapter.load(_batch_lease(), snap_dir="/tmp/snap", bits=3)
        with self.assertRaises(ValueError):
            Lfm3DecAdapter.load(_batch_lease(), snap_dir="")
        with self.assertRaises(NotImplementedError):
            BDecAdapter.load(_batch_lease())

    def test_lazy_delegation_to_lfm3_mlx_module(self):
        fake_pkg = types.ModuleType("lfm3_mlx")
        fake_mod = types.ModuleType("lfm3_mlx.model")
        fake_mod.Dec13Adapter = _FakeDec13
        fake_mod.BDec13Adapter = _FakeBDec13
        with mock.patch.dict(sys.modules, {"lfm3_mlx": fake_pkg, "lfm3_mlx.model": fake_mod}):
            dec = Lfm3DecAdapter.load(_batch_lease(), snap_dir="/fake/snap")
            self.assertEqual(dec.start([1, 2, 3]), 42)
            self.assertEqual(dec.step(42), 43)
            snap = dec.snapshot()
            dec.restore(snap)

            bdec = BDecAdapter.load(_batch_lease(), snap_dir="/fake/snap")
            self.assertIsInstance(bdec, Lfm3BDecAdapter)
            self.assertEqual(bdec.start({"a": [1, 2], "b": [3, 4]}), {"a": 102, "b": 102})
            self.assertEqual(bdec.step({"a": 102, "b": 102}), {"a": 103, "b": 103})
            self.assertEqual(bdec.snapshot("a"), {"lane": "a"})


if __name__ == "__main__":
    unittest.main()
