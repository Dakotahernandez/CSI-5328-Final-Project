"""Unnamed -- legal question answering that refuses to hallucinate.

A research prototype. Outputs are not legal advice, and every citation must be
verified against the primary source.
"""

__version__ = "0.1.0"

DISCLAIMER = (
    "This tool is a research prototype. This is not legal advice. "
    "Every citation must be verified against the primary source before any reliance."
)

__all__ = ["__version__", "DISCLAIMER"]
