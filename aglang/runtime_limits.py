"""Backward-compatible imports for shared runtime limits."""

from python_runtime.runtime_limits import (
    DEFAULT_MEMORY_LIMIT, MAX_ALLOCATION_WORK, MAX_CALL_DEPTH,
    MAX_EXECUTION_FUEL, MAX_LOCAL_SLOTS, MAX_SINGLE_ALLOCATION,
)

__all__ = [
    "DEFAULT_MEMORY_LIMIT", "MAX_ALLOCATION_WORK", "MAX_CALL_DEPTH",
    "MAX_EXECUTION_FUEL", "MAX_LOCAL_SLOTS", "MAX_SINGLE_ALLOCATION",
]
