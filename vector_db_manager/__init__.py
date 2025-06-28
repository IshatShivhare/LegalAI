"""
Vector Database Manager Component

This component manages the vector database operations for storing and retrieving
legal sections. It provides a shared database layer for both dataset preparation
and fine-tuning components.
"""
from .core import VectorDatabase
from .config.settings import VECTOR_DB_CONFIG, VECTOR_DB_DIR

__all__ = ['VectorDatabase', 'VECTOR_DB_CONFIG', 'VECTOR_DB_DIR'] 