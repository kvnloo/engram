"""engram -> z0id Golden 20 dry run. Real engram sink writes 20 tasks x 2 arms; ledger must match exactly.

Always runs engram-side (strict parse, tamper rejection, independent R_i arithmetic). When Z0ID_REPO points at a
z0id checkout (the Trace Zero branch), the same files are ingested by z0id's fail-closed ingest + accounting and
the ledger is compared token-for-token. No private data: tasks are synthetic or the repo-safe public contract.
"""
import importlib
import json
import os
import sys
import tempfile
import unittest

from engram.trace_sink import TraceIntegrityError, parse_bundle
from engram.types import TraceStage, domain_hash

KINDS = ["local_pass", "local_retry_pass", "escalate_pass", "escalate_fail", "wrong_oracle"]
ARM = "arm3"
DOMAIN_ORACLE = "z0id.eval.oracle.v1"


def _read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def _z0id():
    root = os.environ.get("Z0ID_REPO")
    if not root:
        return None
    sys.path.insert(0, root)
    try:
        return importlib.import_module("evals.trace_zero.ingest"), importlib.import_module("evals.trace_zero.accounting")
    finally:
        sys.path.pop(0)


def _cohort(z):
    if z:
        c = z[0].Cohort.load()
        tasks = sorted(c.tasks.values(), key=lambda t: t["task_id"])
        return c.cohort_id, c.oracle_version, c.cohort_digest, tasks
    tasks = [{"task_id": f"S{i:02d}", "oracle_kind": f"K{i % 4}", "task_fingerprint": domain_hash("t", i)} for i in range(20)]
    return "synthetic-v1", "synthetic-oracles-1", domain_hash("c", "synthetic"), tasks


def _digest(cid, ov, t):
    return domain_hash(DOMAIN_ORACLE, {"cohort_id": cid, "oracle_version": ov, "task_id": t["task_id"], "oracle_kind": t["oracle_kind"]})


def _run(sink, cd, t, arm, kind, good, B):
    w = sink.open(f"{t['task_id']}-{arm}", t["task_fingerprint"], arm, cd)
    chain = lambda n: dict(retry_chain_id=n)  # noqa: E731
    if arm == "arm0":
        w.stage(TraceStage.FRONTIER_FALLBACK, frontier_tokens_in=B - B // 4, frontier_tokens_out=B // 4, verdict="pass", oracle_digest=good, **chain("c0"))
        w.finalize()
        return B
    A, ok = 0, True
    if kind == "local_pass":
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=40, local_tokens_out=20, **chain("c0"))
        w.stage(TraceStage.VERIFIER, verdict="pass", oracle_digest=good, **chain("c0"))
    elif kind == "local_retry_pass":
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=40, local_tokens_out=20, **chain("c0"))
        w.stage(TraceStage.VERIFIER, verdict="fail", oracle_digest=good, **chain("c0"))
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=40, local_tokens_out=25, **chain("c1"))
        w.stage(TraceStage.VERIFIER, verdict="pass", oracle_digest=good, **chain("c1"))
    elif kind == "escalate_pass":
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=30, local_tokens_out=10, **chain("c0"))
        w.stage(TraceStage.VERIFIER, verdict="fail", oracle_digest=good, **chain("c0"))
        w.stage(TraceStage.FRONTIER_FALLBACK, frontier_tokens_in=150, frontier_tokens_out=50, verdict="pass", oracle_digest=good, **chain("c1"))
        A = 200
    elif kind == "escalate_fail":
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=30, local_tokens_out=10, **chain("c0"))
        w.stage(TraceStage.FRONTIER_FALLBACK, frontier_tokens_in=90, frontier_tokens_out=30, verdict="fail", oracle_digest=good, **chain("c1"))
        A, ok = 120, False
    else:  # wrong_oracle: a self-consistent chain whose "pass" is bound to the wrong oracle
        w.stage(TraceStage.LOCAL_BATCH, local_tokens_in=10, local_tokens_out=5, **chain("c0"))
        w.stage(TraceStage.VERIFIER, verdict="pass", oracle_digest=domain_hash("x", t["task_id"]), **chain("c0"))
        ok = False
    w.finalize()
    return A if ok else -A  # sign carries pass/fail for the caller's R_i


class Golden20E2E(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from engram.trace_sink import JsonlTraceSink
        self.z = _z0id()
        cid, ov, self.cd, self.tasks = _cohort(self.z)
        self.assertEqual(len(self.tasks), 20)
        sink = JsonlTraceSink(self.tmp.name)
        self.expect = {"B": 0, "A": 0, "R": 0}
        for i, t in enumerate(self.tasks):
            B, good = 1000 + 10 * i, _digest(cid, ov, t)
            _run(sink, self.cd, t, "arm0", "", good, B)
            kind = KINDS[i % 5]
            r = _run(sink, self.cd, t, ARM, kind, good, B)
            A = abs(r) if kind in ("escalate_pass", "escalate_fail") else 0
            passed = kind in ("local_pass", "local_retry_pass", "escalate_pass")
            self.expect["B"] += B
            self.expect["A"] += A
            self.expect["R"] += (B - A) if passed else -A
        self.files = sorted(os.listdir(self.tmp.name))

    def test_no_open_files_left_and_all_parse(self):
        self.assertEqual(len(self.files), 40)
        self.assertTrue(all(f.endswith(".jsonl") for f in self.files))
        for f in self.files:
            b = parse_bundle(_read(os.path.join(self.tmp.name, f)))
            self.assertTrue(b.complete)

    def test_every_tamper_and_truncation_rejected_by_engram(self):
        path = os.path.join(self.tmp.name, self.files[1])
        text = _read(path)
        for n in range(len(text)):
            with self.assertRaises(TraceIntegrityError):
                parse_bundle(text[:n])
        lines = text.split("\n")
        o = json.loads(lines[1])
        o["event"]["frontier_tokens_out"] += 1
        lines[1] = json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self.assertRaises(TraceIntegrityError):
            parse_bundle("\n".join(lines))

    @unittest.skipUnless(os.environ.get("Z0ID_REPO"), "set Z0ID_REPO to a z0id checkout with evals/trace_zero")
    def test_z0id_ingest_matches_engram_ledger_exactly(self):
        ingest, accounting = self.z
        cohort = ingest.Cohort.load()
        res = ingest.ingest_paths([os.path.join(self.tmp.name, f) for f in self.files], cohort)
        self.assertEqual((len(res.accepted), res.rejected), (40, []))  # 0 rejected, 40/40 ingested
        led = accounting.build_ledger(res.accepted, cohort, ARM, rejected=res.rejected)
        t = led["totals"]
        self.assertEqual((t["accounted"], t["tasks"]), (20, 20))  # 100% accounted
        self.assertEqual((t["sum_B"], t["sum_A"], t["sum_R"]), (self.expect["B"], self.expect["A"], self.expect["R"]))
        self.assertEqual(led["reasons"], ["oracle_digest_mismatch"])  # forged-oracle pass is flagged, never certified

    @unittest.skipUnless(os.environ.get("Z0ID_REPO"), "set Z0ID_REPO to a z0id checkout with evals/trace_zero")
    def test_z0id_rejects_every_tampered_engram_bundle(self):
        ingest, _ = self.z
        cohort = ingest.Cohort.load()
        accepted = 0
        for f in self.files:
            text = _read(os.path.join(self.tmp.name, f))
            for bad in (text[:-1], text[: len(text) // 2], text.replace('"verdict":"pass"', '"verdict":"fail"', 1) if '"verdict":"pass"' in text else text + "x\n"):
                try:
                    ingest.ingest_text(bad, cohort)
                    accepted += 1
                except ingest.BundleRejected:
                    pass
        self.assertEqual(accepted, 0)  # 0 tampered/incomplete bundles accepted


if __name__ == "__main__":
    unittest.main()
