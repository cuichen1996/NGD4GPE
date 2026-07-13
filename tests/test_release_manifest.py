from pathlib import Path
import re
import sys
import unittest

from gpe_ngd.config import config_to_dict, load_config


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_main_experiments import RUN_SPECS, _validate_config  # noqa: E402


class ReleaseManifestTests(unittest.TestCase):
    def test_runner_summary_and_configs_use_the_same_run_set(self) -> None:
        expected = {spec.name for spec in RUN_SPECS}
        config_names = {path.stem for path in (ROOT / "configs").glob("*.yaml")}
        self.assertEqual(expected, config_names)

        runner = (ROOT / "scripts" / "run_main_experiments.sh").read_text(
            encoding="utf-8"
        )
        match = re.search(r"EXPERIMENTS=\((.*?)\)", runner, flags=re.DOTALL)
        self.assertIsNotNone(match)
        assert match is not None
        runner_names = set(re.findall(r"^\s+([a-z0-9_]+)\s*$", match.group(1), re.MULTILINE))
        self.assertEqual(expected, runner_names)

    def test_configs_match_the_summary_protocol(self) -> None:
        for spec in RUN_SPECS:
            path = ROOT / "configs" / f"{spec.name}.yaml"
            with self.subTest(run=spec.name):
                config = config_to_dict(load_config(path))
                _validate_config(config, spec, path)
