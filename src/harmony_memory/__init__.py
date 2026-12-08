"""Harmony Memory: long-term memory layer for an AI chat assistant."""

from harmony_memory.config import Settings, load_settings
from harmony_memory.engine import MemoryLayer

__all__ = ["MemoryLayer", "Settings", "load_settings"]
__version__ = "0.1.0"
