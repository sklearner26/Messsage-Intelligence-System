"""
Related-Message Grouping Engine.
Groups messages that refer to the same underlying task, meeting,
event, or request using semantic topic extraction, Jaccard overlap on core subjects,
TF-IDF cosine similarity, and chronological status resolution.
"""

import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    GROUP_PREFIX_STRIP_PATTERNS,
    GROUP_SUFFIX_STRIP_PATTERNS,
    GROUP_COMPLETED_PHRASES,
    GROUP_CANCELLED_PHRASES,
    GROUP_RESCHEDULED_PHRASES,
    GROUP_CONFLICT_PHRASES,
    GROUP_PENDING_PHRASES,
    GROUP_LINK_STOPWORDS,
    TASK_KEYWORDS,
    MEETING_EVENT_KEYWORDS,
    REMINDER_KEYWORDS,
)

EXTENDED_PREFIX_PATTERNS = GROUP_PREFIX_STRIP_PATTERNS + [
    r"^the date for\s+",
    r"^date for\s+",
    r"^the deadline to\s+",
    r"^deadline to\s+",
    r"^the deadline for\s+",
    r"^deadline for\s+",
    r"^we may move\s+",
    r"^has the material for our earlier\s+",
    r"^has the\s+",
    r"^one message says [^,]+, but the latest instruction says\s+",
]

EXTENDED_SUFFIX_PATTERNS = GROUP_SUFFIX_STRIP_PATTERNS + [
    r"\s*stays the same, but the time is now.*$",
    r"\s*is now tomorrow.*$",
    r"\s*is now \d{4}-\d{2}-\d{2}.*$",
    r"\s*been handled\??$",
    r"\s*been handled yet\??$",
    r";\s*i will confirm the schedule later\.?$",
    r",\s*earlier than previously planned\.?.*$",
    r",\s*although the earlier message listed another date\.?$",
    r"\s*might already be finished, but i cannot confirm it\.?$",
]

_PREFIX_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in EXTENDED_PREFIX_PATTERNS
]

_SUFFIX_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in EXTENDED_SUFFIX_PATTERNS
]

_WORD_PATTERN = re.compile(r"[a-z]{3,}")


def _has_task_or_meeting_signal(text):
    lowered = text.lower()
    keyword_hit = any(
        re.search(r"\b" + re.escape(word) + r"\b", lowered)
        for word in TASK_KEYWORDS + MEETING_EVENT_KEYWORDS
    )
    reminder_hit = any(phrase in lowered for phrase in REMINDER_KEYWORDS)
    return keyword_hit or reminder_hit


def extract_subject_key(text):
    """Strip known wrapper phrases to isolate the core subject phrase."""
    working = text.strip()
    changed = True
    passes = 0

    while changed and passes < 10:
        changed = False
        passes += 1

        for pattern in _PREFIX_PATTERNS:
            new_working = pattern.sub("", working).strip()
            if new_working != working:
                working = new_working
                changed = True

        for pattern in _SUFFIX_PATTERNS:
            new_working = pattern.sub("", working).strip()
            if new_working != working:
                working = new_working
                changed = True

    # Strip leading articles and trailing generic suffixes
    working = re.sub(
        r"^(the|a|an|our|your|this|that|my)\s+", "", working, flags=re.IGNORECASE
    )
    working = re.sub(
        r"\s+(session|item|review|discussion|briefing)$",
        r" \1",
        working,
        flags=re.IGNORECASE,
    )
    working = working.strip(" .;:,-'\"").lower()

    if len(working) < 3:
        return ""

    return working


def _significant_words(text):
    words = _WORD_PATTERN.findall(text.lower())
    return {word for word in words if word not in GROUP_LINK_STOPWORDS}


def _jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


class _UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, item_a, item_b):
        root_a, root_b = self.find(item_a), self.find(item_b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def _status_for_cluster(rows):
    """Resolve status using the chronological message stream."""
    status = "pending"
    conflict_seen = False

    for _, row in rows.iterrows():
        lowered = row["masked_message"].lower()

        if any(phrase in lowered for phrase in GROUP_CONFLICT_PHRASES):
            conflict_seen = True
            status = "unclear"
            continue

        if any(phrase in lowered for phrase in GROUP_CANCELLED_PHRASES):
            status = "cancelled"
            continue

        if any(phrase in lowered for phrase in GROUP_COMPLETED_PHRASES):
            status = "completed"
            continue

        if any(phrase in lowered for phrase in GROUP_RESCHEDULED_PHRASES):
            status = "rescheduled"
            continue

        if any(phrase in lowered for phrase in GROUP_PENDING_PHRASES):
            if status not in ("completed", "cancelled", "rescheduled"):
                status = "in progress"

    return status, conflict_seen


def _latest_deadline_for_cluster(rows, task_lookup):
    latest_deadline = None
    deadline_values_seen = set()

    for _, row in rows.iterrows():
        items = task_lookup.get(row["message_id"], [])

        for item in items:
            deadline = item.get("date_or_deadline")
            if deadline and deadline != "unresolved":
                deadline_values_seen.add(deadline)
                latest_deadline = deadline

        match = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", row["masked_message"])
        if match:
            deadline_values_seen.add(match.group(0))
            latest_deadline = match.group(0)

    deadline_changed = len(deadline_values_seen) > 1

    return (
        latest_deadline if latest_deadline else "unresolved",
        deadline_changed,
        list(deadline_values_seen),
    )


def _related_item_ids(rows, task_lookup):
    item_ids = []
    for _, row in rows.iterrows():
        for item in task_lookup.get(row["message_id"], []):
            item_ids.append(item["item_id"])
    return list(dict.fromkeys(item_ids))


def _group_title(rows, subject_keys):
    for message_id in rows["message_id"]:
        key = subject_keys.get(message_id, "")
        if key and len(key) >= 4:
            return key[:1].upper() + key[1:]

    fallback = rows.iloc[0]["masked_message"].strip()
    return (fallback[:60] + "...") if len(fallback) > 60 else fallback


def _summary_for_cluster(rows, status, latest_deadline):
    count = len(rows)
    first_text = rows.iloc[0]["masked_message"].strip().rstrip(".")
    last_text = rows.iloc[-1]["masked_message"].strip().rstrip(".")

    status_phrase = {
        "completed": "has been confirmed as completed",
        "cancelled": "has been cancelled and is no longer required",
        "rescheduled": f"was rescheduled (latest schedule: {latest_deadline})"
        if latest_deadline != "unresolved"
        else "has been rescheduled to a new time",
        "pending": "is pending action",
        "in progress": "is currently in progress with active follow-ups",
        "unclear": "has an uncertain or conflicting status that requires confirmation",
    }.get(status, "is tracked in the system")

    if count == 1:
        return f"Single message recorded: \"{first_text}\". Current status: {status}."

    return (
        f"{count} related messages were connected on this topic. "
        f"Initial reference: \"{first_text}\". "
        f"Latest update: \"{last_text}\". "
        f"Overall, this item {status_phrase}."
    )


def group_related_messages(classification_df, dataframe, task_results):
    if classification_df.empty:
        return pd.DataFrame(
            columns=[
                "group_id",
                "title",
                "related_message_ids",
                "related_item_ids",
                "status",
                "latest_deadline",
                "summary",
                "confidence",
            ]
        )

    merged = classification_df.merge(
        dataframe[["message_id", "timestamp", "sender"]],
        on="message_id",
        how="left",
    )

    merged = merged.sort_values(
        ["timestamp", "message_id"], kind="stable"
    ).reset_index(drop=True)

    task_lookup = {}
    if isinstance(task_results, pd.DataFrame):
        task_list = task_results.to_dict("records")
    else:
        task_list = task_results or []

    for item in task_list:
        task_lookup.setdefault(
            item.get("source_message_id", item.get("message_id")), []
        ).append(item)

    texts = merged["masked_message"].fillna("").tolist()

    subject_keys = {}
    has_signal = []

    for message_id, text in zip(merged["message_id"], texts):
        subject_keys[message_id] = extract_subject_key(text)
        has_signal.append(_has_task_or_meeting_signal(text))

    # Compute significant words on the SUBJECT KEYS (not the template text)
    keys_list = [subject_keys[mid] for mid in merged["message_id"]]
    key_word_sets = [_significant_words(k) for k in keys_list]

    n = len(merged)
    union_find = _UnionFind(n)

    # Vectorize cleaned subject keys that have substance
    valid_key_docs = [k if len(k) >= 3 else "" for k in keys_list]
    key_tfidf_matrix = None
    if any(valid_key_docs):
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
        )
        try:
            key_tfidf_matrix = vectorizer.fit_transform(valid_key_docs)
        except ValueError:
            key_tfidf_matrix = None

    key_sim_matrix = (
        cosine_similarity(key_tfidf_matrix) if key_tfidf_matrix is not None else None
    )

    for i in range(n):
        for j in range(i + 1, n):
            key_i = keys_list[i]
            key_j = keys_list[j]

            # Direct subject match
            same_subject = False
            if key_i and key_j:
                if key_i == key_j:
                    same_subject = True
                elif key_i in key_j or key_j in key_i:
                    if min(len(key_i), len(key_j)) >= 5:
                        same_subject = True

            # Subject-level Jaccard & TF-IDF
            jaccard_score = _jaccard(key_word_sets[i], key_word_sets[j])
            tfidf_score = (
                float(key_sim_matrix[i, j])
                if key_sim_matrix is not None and key_i and key_j
                else 0.0
            )

            linked = (
                same_subject
                or (jaccard_score >= 0.50 and len(key_word_sets[i] & key_word_sets[j]) >= 2)
                or (tfidf_score >= 0.55 and min(len(key_i), len(key_j)) >= 5)
            )

            if linked:
                union_find.union(i, j)

    clusters = {}
    for index in range(n):
        root = union_find.find(index)
        clusters.setdefault(root, []).append(index)

    groups = []
    group_counter = 0

    for indices in clusters.values():
        rows = merged.iloc[indices].sort_values(
            ["timestamp", "message_id"], kind="stable"
        )

        status, conflict_seen = _status_for_cluster(rows)
        latest_deadline, deadline_changed, all_deadlines = (
            _latest_deadline_for_cluster(rows, task_lookup)
        )

        related_message_ids = rows["message_id"].tolist()
        related_item_ids = _related_item_ids(rows, task_lookup)
        title = _group_title(rows, subject_keys)
        summary = _summary_for_cluster(rows, status, latest_deadline)

        confidence = 0.88 if len(rows) > 1 else 0.85
        if conflict_seen:
            confidence = min(confidence, 0.75)

        confidence = round(float(max(0.40, min(0.98, confidence))), 2)
        group_counter += 1

        groups.append(
            {
                "group_id": f"GROUP_{group_counter:03d}",
                "title": title,
                "related_message_ids": related_message_ids,
                "related_item_ids": related_item_ids,
                "status": status,
                "latest_deadline": latest_deadline,
                "deadline_changed": deadline_changed,
                "conflicting": conflict_seen,
                "summary": summary,
                "confidence": confidence,
            }
        )

    groups.sort(key=lambda g: (-len(g["related_message_ids"]), g["group_id"]))
    return pd.DataFrame(groups)


def message_to_group_lookup(groups_df):
    lookup = {}
    if groups_df.empty:
        return lookup

    for _, group in groups_df.iterrows():
        for message_id in group["related_message_ids"]:
            lookup[message_id] = group.to_dict()

    return lookup
