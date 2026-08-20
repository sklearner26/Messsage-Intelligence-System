"""
Related-Message Grouping Module.
Re-exports functionality from grouping_engine.py.
"""

from grouping_engine import (
    group_related_messages,
    extract_subject_key,
    message_to_group_lookup,
)

__all__ = [
    "group_related_messages",
    "extract_subject_key",
    "message_to_group_lookup",
]