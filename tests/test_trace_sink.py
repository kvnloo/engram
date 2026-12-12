import json
import os
import tempfile
import unittest

from engram.trace_sink import JsonlTraceSink, MemoryTraceSink, TraceIntegrityError, parse_bundle, read_bundle
from engram.types import TraceStage

FP = "a" * 64
CD = "b" * 64
D = "c" * 64


def build(sink, tid="t-1", n_local=2):
    w = sink.open(tid, FP, "treatment", CD)
    w.stage(TraceStage.L1A_EXACT, wall_ms=1, cache_hit=False, ts_utc="2026-01-01T00:00:00.000000Z")
    for i in range(n_local):
        w.stage(TraceStage.LOCAL_REFLEX, wall_ms=5, local_tokens_in=10, local_tokens_out=4, retry_chain_id="r1",
                model_id="lfm3-q4g64", cartridge_set=("b", "a"), epoch=3, verdict="fail" if i < n_local - 1 else "pass",
                ts_utc="2026-01-01T00:00:01.000000Z")
    w.stage(TraceStage.VERIFIER, verdict="pass", oracle_digest=D, ts_utc="2026-01-01T00:00:02.000000Z")
    return w.finalize()


class TraceSinkTests(unittest.TestCase):
    def good_text(self):
        s = MemoryTraceSink()
        build(s)
        return s.text("t-1")

    def reason(self, text, **kw):
        with self.assertRaises(TraceIntegrityError) as cm:
            parse_bundle(text, **kw)
        return cm.exception.reason

    def test_roundtrip_and_token_sums(self):
        s = MemoryTraceSink()
        b = build(s)
        p = parse_bundle(s.text("t-1"))
        self.assertEqual(p, b)
        self.assertTrue(p.complete)
        self.assertEqual(p.local_tokens(), 28)
        self.assertEqual(p.events[1].cartridge_set, ("b", "a"))  # order preserved

    def test_file_sink_atomic_finalize(self):
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlTraceSink(d)
            w = sink.open("t-9", FP, "control", CD)
            w.stage("l1a_exact")
            self.assertTrue(os.path.exists(os.path.join(d, "t-9.jsonl.open")))
            self.assertFalse(os.path.exists(os.path.join(d, "t-9.jsonl")))
            w.finalize()
            self.assertFalse(os.path.exists(os.path.join(d, "t-9.jsonl.open")))
            self.assertTrue(read_bundle(os.path.join(d, "t-9.jsonl")).complete)
            with self.assertRaises(FileExistsError):
                sink.open("t-9", FP, "control", CD)

    def test_unfinalized_is_incomplete(self):
        s = MemoryTraceSink()
        w = s.open("t-1", FP, "treatment", CD)
        w.stage("l1a_exact")
        self.assertEqual(self.reason(s.text("t-1")), "missing_final")
        self.assertFalse(parse_bundle(s.text("t-1"), require_complete=False).complete)

    def test_truncation_at_every_boundary(self):
        text = self.good_text()
        lines = text.splitlines(keepends=True)
        for k in range(1, len(lines)):  # drop the tail at each line boundary
            self.assertEqual(self.reason("".join(lines[:k])), "missing_final")
        self.assertEqual(self.reason(text[:-7]), "truncated_line")
        self.assertEqual(self.reason(""), "empty_trace")

    def test_mutating_any_event_byte_is_rejected(self):
        text = self.good_text()
        lines = text.splitlines(keepends=True)
        for i in range(1, len(lines) - 1):
            o = json.loads(lines[i])
            o["event"]["local_tokens_out"] += 1  # inflate/deflate a counter, keep the stale hash
            mut = lines[:i] + [json.dumps(o, sort_keys=True, separators=(",", ":")) + "\n"] + lines[i + 1:]
            self.assertEqual(self.reason("".join(mut)), "event_hash_mismatch")

    def test_recomputed_event_hash_still_breaks_chain(self):
        lines = self.good_text().splitlines(keepends=True)
        o = json.loads(lines[2])
        o["event"]["local_tokens_out"] = 0
        from engram.types import TraceEvent
        o["event_sha256"] = TraceEvent.from_body(o["event"]).event_sha256
        mut = lines[:2] + [json.dumps(o, sort_keys=True, separators=(",", ":")) + "\n"] + lines[3:]
        self.assertEqual(self.reason("".join(mut)), "chain_prev_mismatch")

    def test_reorder_delete_duplicate_and_trailing(self):
        lines = self.good_text().splitlines(keepends=True)
        self.assertEqual(self.reason("".join([lines[0], lines[2], lines[1]] + lines[3:])), "seq_gap")
        self.assertEqual(self.reason("".join(lines[:2] + lines[3:])), "seq_gap")
        self.assertEqual(self.reason("".join(lines[:2] + [lines[2], lines[2]] + lines[3:])), "seq_gap")
        self.assertEqual(self.reason("".join(lines) + lines[1]), "data_after_final")

    def test_header_and_final_tampering(self):
        lines = self.good_text().splitlines(keepends=True)
        h = json.loads(lines[0])
        h["arm"] = "control"
        bad_h = json.dumps(h, sort_keys=True, separators=(",", ":")) + "\n"
        self.assertEqual(self.reason("".join([bad_h] + lines[1:])), "genesis_mismatch")
        f = json.loads(lines[-1])
        f["event_count"] += 1
        bad_f = json.dumps(f, sort_keys=True, separators=(",", ":")) + "\n"
        self.assertEqual(self.reason("".join(lines[:-1] + [bad_f])), "final_count_mismatch")
        self.assertEqual(self.reason("".join(lines).replace("\n", "\r\n", 1)), "non_canonical_line")

    def test_input_validation(self):
        s = MemoryTraceSink()
        with self.assertRaises(ValueError):
            s.open("../evil", FP, "treatment", CD)
        w = s.open("t-2", FP, "treatment", CD)
        for kw in ({"wall_ms": -1}, {"verdict": "maybe"}, {"oracle_digest": "xyz"}, {"cartridge_set": "ab"}, {"local_tokens_in": True}):
            with self.assertRaises(ValueError):
                w.stage("verifier", **kw)
        w.finalize()
        with self.assertRaises(RuntimeError):
            w.stage("verifier")


if __name__ == "__main__":
    unittest.main()
