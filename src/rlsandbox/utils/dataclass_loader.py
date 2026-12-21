from collections.abc import Mapping
from dataclasses import is_dataclass
from typing import Any
from ..core.configs import PlatformConfig
from typing import TypeVar
from pydantic import TypeAdapter


T = TypeVar("T")

def _build(tp: type[T], value: dict) -> T:
    if not isinstance(tp, type) or not is_dataclass(tp):
        raise TypeError("tp must be a dataclass type.")
    """Build and validate a dataclass from a dictionary."""
    return TypeAdapter(tp).validate_python(value)


def platform_config_from_dict(data: Mapping[str, Any], tp: type[T] | None = None) -> T | PlatformConfig:
    """Build and validate a dataclass configuration from a dictionary."""
    if tp is not None:
        if not isinstance(tp, type) or not is_dataclass(tp):
            raise TypeError("tp must be a dataclass type.")
        return _build(tp, dict(data))
    return _build(PlatformConfig, dict(data))


def default_config_dict(tp: type[T] | None = None) -> dict[str, Any]:
    """Return the default configuration as a JSON-compatible dictionary."""
    if tp is not None:
        if not isinstance(tp, type) or not is_dataclass(tp):
            raise TypeError("tp must be a dataclass type.")
        config = tp()
    else:
        config = platform_config_from_dict({})
    return TypeAdapter(type(config)).dump_python(config, mode="json", serialize_as_any=True)
