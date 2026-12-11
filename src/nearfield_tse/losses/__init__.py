"""Loss implementations; importing this package populates LOSS_REGISTRY."""

from .baseline_losses import ActiveInactiveSDRLoss
from .v2_losses import NearfieldMultiTaskLoss, cross_radius_consistency_loss

__all__ = ["ActiveInactiveSDRLoss", "NearfieldMultiTaskLoss", "cross_radius_consistency_loss"]
