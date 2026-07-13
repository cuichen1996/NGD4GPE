from __future__ import annotations

from .sobolev import SobolevMVP
from .sobolev_implicit import SobolevFullyImplicitMVP, SobolevImplicitMVP
from .l2 import L2MVP
from .h1 import H1MVP
from .base import MetricMVP


SOBOLEV_MVP_MODES = {"explicit", "hybrid_implicit", "fully_implicit"}


def _sobolev_mode(cfg) -> str:
    mode = getattr(cfg, "sobolev_mvp_mode", "fully_implicit").lower()
    if mode not in SOBOLEV_MVP_MODES:
        choices = ", ".join(sorted(SOBOLEV_MVP_MODES))
        raise ValueError(f"Unknown Sobolev MVP mode {mode!r}; choose one of: {choices}.")
    return mode


def build_metric(cfg) -> MetricMVP:
    """Instantiate a MetricMVP from a MetricConfig.

    Sobolev selection uses an explicit mode::

        metric:
          type: sobolev
          sobolev_mvp_mode: fully_implicit
    """
    t = cfg.type.lower()

    if t == "sobolev":
        mode = _sobolev_mode(cfg)
        if mode != "explicit":
            raise ValueError(
                f"sobolev_mvp_mode={mode!r} requires build_metric_with_model()."
            )
        return SobolevMVP()

    if t == "l2":
        return L2MVP()
    if t == "h1":
        return H1MVP()
    raise ValueError(f"Unknown metric type: {cfg.type!r}")


def build_metric_with_model(cfg, model) -> MetricMVP:
    """Like build_metric but accepts a model for implicit variants.

    Parameters
    ----------
    cfg:   MetricConfig dataclass.
    model: torch.nn.Module (log-amplitude network).

    Returns
    -------
    MetricMVP instance.
    """
    t = cfg.type.lower()
    if t == "sobolev":
        mode = _sobolev_mode(cfg)
        batch_size = getattr(cfg, "implicit_batch_size", 0)
        if mode == "explicit":
            return SobolevMVP()
        if mode == "hybrid_implicit":
            return SobolevImplicitMVP(model=model, sample_batch_size=batch_size)
        return SobolevFullyImplicitMVP(model=model, sample_batch_size=batch_size)
    if t == "l2":
        return L2MVP()
    if t == "h1":
        return H1MVP()
    raise ValueError(f"Unknown metric type: {cfg.type!r}")
