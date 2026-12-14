"""Declarations supplied by the Python host."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .types import AgType


@dataclass(frozen=True)
class HostFunction:
    """A typed function implemented by the embedding host."""
    params: tuple[AgType, ...]
    returns: AgType
    implementation: Callable[..., object]


@dataclass(frozen=True)
class HostModule:
    """Types and functions explicitly made available to AgLang programs."""
    structs: Mapping[str, Mapping[str, AgType]]
    functions: Mapping[str, HostFunction]
