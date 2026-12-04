"""DualGate-DEC Ablation Suite."""

from .registry import ABLATION_REGISTRY, list_variants
from .runner import run_ablation_suite

__all__ = ["ABLATION_REGISTRY", "list_variants", "run_ablation_suite"]
