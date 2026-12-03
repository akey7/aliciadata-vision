"""Load YAML config files into validated Pydantic models."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


def load_yaml_config[ModelT: BaseModel](path: Path | str, model_type: type[ModelT]) -> ModelT:
    """Read a YAML file and validate it against ``model_type``.

    Args:
        path: Path to the YAML file.
        model_type: Pydantic model class describing the config.

    Returns:
        The validated config.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is empty or its top level is not a mapping.
        pydantic.ValidationError: If the content does not match the schema.
    """
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        raise ValueError(f"Config file is empty: {config_path}")
    if not isinstance(raw, dict):
        raise ValueError(
            f"Config file must contain a mapping at the top level, got "
            f"{type(raw).__name__}: {config_path}"
        )
    return model_type.model_validate(raw)
