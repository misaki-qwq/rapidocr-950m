"""Standalone self-contained GTX 950M (Maxwell sm_50) native CUDA backend for RapidOCR."""

__version__ = "1.0.0"

from ._autohook import install

__all__ = ["__version__", "install"]
