import os
import tempfile
import unittest
from unittest import mock

from engram import GPUBusy, busy_processes, require_gpu_free
from engram.gate_client import GateClient
from tests.support import MockGateBroker

CLEAN = {k: v for k, v in os.environ.items() if k not in ("ENGRAM_ALLOW_GPU", "L1_ALLOW_GPU", "MLX_DSPARK_FORCE_SMALL_M")}


class GpuGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        env = dict(CLEAN, ENGRAM_GPU_LOCK=os.path.join(self.tmp, "no.lock"))
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_refuses_without_opt_in_then_without_broker(self):
        dead = GateClient(os.path.join(self.tmp, "absent.sock"), env={})
        with self.assertRaises(GPUBusy):
            require_gpu_free(dead)
        os.environ["ENGRAM_ALLOW_GPU"] = "1"
        with self.assertRaises(GPUBusy) as cm:
            require_gpu_free(dead)  # a missing broker is not permission
        self.assertIn("broker_absent", str(cm.exception))

    def test_grants_one_lease_and_honours_lock_and_forbidden_env(self):
        os.environ["ENGRAM_ALLOW_GPU"] = "1"
        with MockGateBroker() as broker:
            client = GateClient(broker.path, env={}, clock=broker.clock)
            self.assertEqual(require_gpu_free(client).role, "batch")
            with self.assertRaises(GPUBusy):
                require_gpu_free(client)  # one outstanding batch lease
            broker.lease = None
            open(os.environ["ENGRAM_GPU_LOCK"], "w").close()
            with self.assertRaises(GPUBusy):
                require_gpu_free(client)
            os.unlink(os.environ["ENGRAM_GPU_LOCK"])
            forbidden = GateClient(broker.path, env={"MLX_DSPARK_FORCE_SMALL_M": "1"}, clock=broker.clock)
            with self.assertRaises(GPUBusy):
                require_gpu_free(forbidden)

    def test_ps_scan_is_diagnostic_only(self):
        self.assertTrue(busy_processes(ps_output="99999 python3 mlx_lm.server --port 8080\n"))
        self.assertFalse(busy_processes(ps_output="99999 python3 -m engram.server\n"))


if __name__ == "__main__":
    unittest.main()
