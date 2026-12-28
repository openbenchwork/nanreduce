"""Exceptions raised by nanreduce."""

from __future__ import annotations


class NanReduceError(ValueError):
    """Base error for nanreduce API rejections."""


class UnsupportedReductionError(NanReduceError):
    """The dtype, function or input object is outside the supported contract."""


class InvalidAxisError(NanReduceError):
    """The axis specification is invalid for the input array."""
