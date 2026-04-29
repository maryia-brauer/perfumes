from typing import Any, TypeAlias

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix  # pyright: ignore[reportMissingTypeStubs]

NDA: TypeAlias = np.ndarray[Any, Any]
MAT: TypeAlias = np.ndarray[Any, Any] | pd.DataFrame | spmatrix
FLA: TypeAlias = np.floating[Any]
FLL: TypeAlias = float | list[float]
SHP: TypeAlias = tuple[int, ...]
