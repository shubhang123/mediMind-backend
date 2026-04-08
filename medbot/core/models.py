"""
Data models used across the application.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np


@dataclass
class MedicalDocument:
    """Structured medical document representation."""

    doc_id: str
    title: str
    content: str
    chunks: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    entities: List[Dict[str, Any]]


@dataclass
class SearchResult:
    """Search result with confidence and context."""

    doc_id: str
    chunk_id: str
    content: str
    score: float
    metadata: Dict[str, Any]
    graph_context: Optional[Dict[str, Any]] = None
