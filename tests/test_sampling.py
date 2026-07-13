import torch
import torch.nn as nn
import unittest

from gpe_ngd.sampling.mcmc import HMC


class GaussianLogWavefunction(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -0.5 * x.square().sum(dim=1)


class HMCTests(unittest.TestCase):
    def test_trajectories_outside_the_domain_are_rejected(self) -> None:
        torch.manual_seed(7)
        model = GaussianLogWavefunction()
        sampler = HMC(
            domain_half=0.1,
            step_size=0.5,
            leapfrog_steps=5,
            target_accept=0.65,
            adapt_rate=0.0,
        )
        initial = torch.zeros(256, 2)
        samples, _ = sampler.step(model, initial, n_steps=3)
        self.assertTrue(bool(torch.all(samples > -0.1)))
        self.assertTrue(bool(torch.all(samples < 0.1)))
