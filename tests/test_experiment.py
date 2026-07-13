import json
from pathlib import Path
import tempfile
import textwrap
import unittest

import yaml

import gpe_ngd


SMOKE_CONFIG = """
experiment:
  name: smoke
  seed: 7
problem:
  dim: 1
  domain_half_size: 2.0
  potential:
    type: harmonic
    beta: 0.0
model:
  type: log_wavefunction
  hidden_dim: 4
  depth: 1
  activation: tanh
sampling:
  type: metropolis_hastings
  n_walkers: 8
  step_size: 0.2
  burn_in: 1
  steps_per_epoch: 1
normalization:
  type: grid
  grid_resolution: 8
metric:
  type: l2
preconditioner:
  type: nystrom
  rank: 2
  update_freq: 1
solver:
  type: pcg
  max_iter: 2
  tol: 1.0e-5
optimizer:
  grad_clip: 0.5
training:
  n_epochs: 1
  checkpoint_every: 1
  jacobian_batch_size: 8
logging:
  format: jsonl
  console_every: 1
"""


class ExperimentTests(unittest.TestCase):
    def test_python_api_writes_a_complete_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "smoke.yaml"
            config_path.write_text(textwrap.dedent(SMOKE_CONFIG), encoding="utf-8")
            run_dir = root / "run"

            history = gpe_ngd.train(
                config_path,
                output_dir=run_dir,
                n_epochs=2,
                verbose=False,
            )

            expected = {
                "config.yaml",
                "metrics.jsonl",
                "best_model.pt",
                "final_walkers.pt",
                "final_summary.json",
            }
            self.assertTrue(expected.issubset({path.name for path in run_dir.iterdir()}))
            self.assertEqual(len(history.records), 2)
            self.assertEqual(history.best_epoch, history._trainer.best_metrics.epoch)
            self.assertEqual(
                history.best_residual,
                history._trainer.best_metrics.local_variance,
            )

            effective = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
            self.assertEqual(effective["training"]["n_epochs"], 2)
            summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["epochs"], 2)
            self.assertEqual(summary["best_epoch"], history.best_epoch)

            with self.assertRaises(FileExistsError):
                gpe_ngd.train(config_path, output_dir=run_dir, verbose=False)
