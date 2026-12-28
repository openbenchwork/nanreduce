"""nanreduce: audit and repair silent all-NaN NumPy reductions."""

from .detect import call_numpy_reduction, detect_silent, scan_array
from .errors import InvalidAxisError, NanReduceError, UnsupportedReductionError
from .oracle import OracleResult, oracle_reduce
from .safe import SafeResult, safe_nanprod, safe_nansum, safe_reduce
from .validation import (
    FUNCTIONS,
    SUPPORTED_DTYPE_NAMES,
    SUPPORTED_FUNCTION_NAMES,
)

__version__ = "0.1.0"

__all__ = [
    "FUNCTIONS",
    "SUPPORTED_DTYPE_NAMES",
    "SUPPORTED_FUNCTION_NAMES",
    "InvalidAxisError",
    "NanReduceError",
    "OracleResult",
    "SafeResult",
    "UnsupportedReductionError",
    "call_numpy_reduction",
    "detect_silent",
    "oracle_reduce",
    "safe_nanprod",
    "safe_nansum",
    "safe_reduce",
    "scan_array",
]
