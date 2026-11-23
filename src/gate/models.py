"""The $0 model allowlist. Every model a run uses must be listed in configs/free_models.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FREE_MODELS_PATH = REPO_ROOT / "configs" / "free_models.yaml"


class NotFreeError(ValueError):
    """Raised when a run would use a model that is not on the free list."""


def load_free_models(path: Path = FREE_MODELS_PATH) -> dict[str, dict]:
    data = yaml.safe_load(path.read_text()) or {}
    return data.get("models") or {}


def check_free(model_ids: list[str], free_models: dict[str, dict] | None = None) -> None:
    """Raise NotFreeError naming every model that is not on the free list."""
    free = load_free_models() if free_models is None else free_models
    bad = sorted({m for m in model_ids if m not in free})
    if bad:
        raise NotFreeError(
            f"Not on the free list (configs/free_models.yaml): {', '.join(bad)}. "
            "tau2 defaults to paid models, so every model must be set explicitly."
        )
