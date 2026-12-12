import json
import unittest

from engram.z0_contract import (CONTRACT_VERSION, ContractError, PartitionKey, RetirementReceipt, RetirementRequest,
                                from_json, to_json)

H = "a" * 64


def part(tier="private", ph=H, tc="math"):
    return PartitionKey(tc, ph, tier)


def req(**kw):
    base = dict(request_id="r1", partition=part(), prompt_sha256="c" * 64, attempt_id="a1", retry_chain_id="ch1",
                baseline_frontier_tokens=100, cartridge_set=("c1", "c2"))
    base.update(kw)
    return RetirementRequest(**base)


def rcpt(**kw):
    base = dict(request_id="r1", attempt_id="a1", parent_attempt_id=None, retry_chain_id="ch1", stage="L1_A_DETERMINISTIC",
                outcome="retired", partition=part(), retired_frontier_tokens=100, frontier_tokens_spent=0, local_tokens=0)
    base.update(kw)
    return RetirementReceipt(**base)


class ContractTests(unittest.TestCase):
    def test_roundtrip(self):
        for o in (req(), req(parent_attempt_id="a0", side_effectful=True), rcpt(), rcpt(outcome="escalated", retired_frontier_tokens=0)):
            self.assertEqual(from_json(to_json(o)), o)

    def test_scope_is_partition_equality(self):
        self.assertEqual(part().scope, part().scope)
        for other in (part(tier="public"), part(ph="b" * 64), part(tc="json")):
            self.assertNotEqual(part().scope, other.scope)

    def test_frozen(self):
        with self.assertRaises(Exception):
            req().request_id = "x"

    def test_strict_rejections(self):
        good = json.loads(to_json(req()))
        cases = [
            {**good, "v": "engram.z0_contract.v0"}, {**good, "kind": "nope"}, {**good, "extra": 1},
            {**good, "body": {**good["body"], "surprise": 1}},
            {**good, "body": {k: v for k, v in good["body"].items() if k != "epoch"}},
            {**good, "body": {**good["body"], "baseline_frontier_tokens": -1}},
            {**good, "body": {**good["body"], "prompt_sha256": "zz"}},
            {**good, "body": {**good["body"], "partition": {**good["body"]["partition"], "privacy_tier": "secret"}}},
        ]
        for c in cases:
            with self.assertRaises(ContractError, msg=str(c)[:80]):
                from_json(json.dumps(c))
        for bad in ("not json", "[]", "{}"):
            with self.assertRaises(ContractError):
                from_json(bad)

    def test_receipt_cannot_claim_retirement_without_retiring(self):
        with self.assertRaises(ContractError):
            rcpt(outcome="escalated", retired_frontier_tokens=5)

    def test_digest_commits_to_every_field(self):
        self.assertNotEqual(rcpt().sha256(), rcpt(retired_frontier_tokens=99).sha256())
        self.assertNotEqual(rcpt().sha256(), rcpt(partition=part("team")).sha256())
        self.assertEqual(CONTRACT_VERSION, json.loads(to_json(rcpt()))["v"])

    def test_no_engram_imports(self):
        import engram.z0_contract as m
        with open(m.__file__, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("from .", src)
        self.assertNotIn("import engram", src)
