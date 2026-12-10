"""Loss implementations; importing this package populates LOSS_REGISTRY."""

from .baseline_losses import ActiveInactiveSDRLoss

__all__ = ["ActiveInactiveSDRLoss"]
