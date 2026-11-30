import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from opinel_mac import ROOT, configure_environment

try:
    import mlx.core as mx
except ImportError:
    mx = None


class AttentionCacheEnvironmentTests(unittest.TestCase):
    def test_configuration_selects_full_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop("OLALA_TPA_CACHE", None)
            configure_environment()
            self.assertEqual(os.environ["OLALA_TPA_CACHE"], "full")

    def test_configuration_preserves_an_explicit_policy(self):
        for policy in ("full", "factored", "auto"):
            with self.subTest(policy=policy), patch.dict(os.environ, OLALA_TPA_CACHE=policy):
                configure_environment()
                self.assertEqual(os.environ["OLALA_TPA_CACHE"], policy)

    def test_python_loader_configures_the_cache_before_loading_the_model(self):
        from opinel_mlx import load_mlx_model

        with patch.dict(os.environ), patch("opinel_mlx.validate_provenance", side_effect=ValueError("fixture")):
            os.environ.pop("OLALA_TPA_CACHE", None)
            with self.assertRaisesRegex(ValueError, "fixture"):
                load_mlx_model(ROOT / "models" / "fixture", "cpu")
            self.assertEqual(os.environ["OLALA_TPA_CACHE"], "full")


@unittest.skipIf(mx is None, "MLX absent de cet environnement")
class AttentionCachePolicyTests(unittest.TestCase):
    def cache_type(self, setting, fused=True):
        # A fresh process exercises the import-time environment setting. Pretend
        # the GPU supports factored decode, without using a GPU or real weights.
        environment = os.environ.copy()
        environment.pop("OLALA_TPA_CACHE", None)
        if setting is not None:
            environment["OLALA_TPA_CACHE"] = setting
        code = """
from opinel_mac import configure_environment
configure_environment()
import mlx.core as mx
mx.set_default_device(mx.cpu)
from types import SimpleNamespace
from vendor.ovh_olala import model
model._factored_fused = lambda layers: FUSED
cache = model.make_cache([SimpleNamespace(layer_type="M"), SimpleNamespace(layer_type="V")])
print(type(cache[1][0]).__name__)
""".replace("FUSED", repr(fused))
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=environment,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()

    def test_default_keeps_full_cache_even_when_factored_decode_is_available(self):
        self.assertEqual(self.cache_type(None), "KVCache")

    def test_explicit_policies_remain_available(self):
        for policy, expected in (("full", "KVCache"), ("factored", "FactoredKVCache"),
                                 ("auto", "FactoredKVCache")):
            with self.subTest(policy=policy):
                self.assertEqual(self.cache_type(policy), expected)

    def test_explicit_auto_uses_full_without_a_fused_factored_backend(self):
        self.assertEqual(self.cache_type("auto", fused=False), "KVCache")


if __name__ == "__main__":
    unittest.main()
