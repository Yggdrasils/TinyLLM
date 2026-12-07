"""Load YAML and resolve project-relative paths without stage-specific policy."""

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Resolve relative paths from the repository root, independent of cwd."""
    path = Path(path)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def load_config(path: str | Path) -> dict:
    """Read one YAML mapping; phase-specific validation belongs to its caller."""
    with resolve_path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping")
    return config
