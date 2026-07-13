import os
from pathlib import Path
import tempfile
import unittest

from gpe_ngd.config import load_config, resolve_config_path


ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_all_released_configs_are_valid(self) -> None:
        configs = sorted((ROOT / "configs").glob("*.yaml"))
        self.assertEqual(len(configs), 12)
        for path in configs:
            with self.subTest(config=path.name):
                load_config(path)

    def test_unknown_config_fields_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text(
                "metric:\n  type: l2\n  compile_mvp: false\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unknown field"):
                load_config(path)

    def test_reference_paths_resolve_from_an_absolute_config(self) -> None:
        config_path = ROOT / "configs" / "2d_lattice_sobolev.yaml"
        config = load_config(config_path)
        self.assertIsNotNone(config.problem.reference)
        assert config.problem.reference is not None
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                resolved = resolve_config_path(
                    config_path, config.problem.reference.path
                )
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(resolved, ROOT / "data" / "dftk_2D_kappa_250.npz")
