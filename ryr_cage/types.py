"""Shared type aliases used throughout the package and command-line tools."""
from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

AnyArray: TypeAlias = npt.NDArray[Any]
FloatArray: TypeAlias = npt.NDArray[np.float64]
Int32Array: TypeAlias = npt.NDArray[np.int32]
Int64Array: TypeAlias = npt.NDArray[np.int64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]
Kernel: TypeAlias = tuple[AnyArray, ...]
ObservationData: TypeAlias = tuple[AnyArray, AnyArray, AnyArray, AnyArray]
Config: TypeAlias = dict[str, Any]
