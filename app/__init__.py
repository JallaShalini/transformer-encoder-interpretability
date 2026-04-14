"""Streamlit app package for Transformer encoder interpretability.

This package exposes the main entrypoint so that tests and the root
wrapper script can import it without relying on implicit module names.
"""

from .app import main  # re-export for convenience

__all__ = ["main"]
