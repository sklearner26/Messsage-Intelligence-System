"""
Priority and Action Engine.
Assigns actionable messages and tasks a priority (Critical, High, Medium, Low)
using multi-signal scoring: deadline proximity, urgency indicators,
sender authority, linked sensitivity, response requirements, and group-level updates.
"""

import re
from datetime import datetime, timedelta
import pandas as pd

from config import (
    HIGH_PRIORITY_WORDS,
    RESPONSE_REQUIRED_KEYWORDS,
    AUTHORITY_SENDER_KEYWORDS,
    PRIORITY_SCORE_WEIGHTS,
    PRIORITY_SCORE_THRESHOLDS,
    PRIORITY_DEFAULT_LEVEL,
    DUE_SOON_WINDOW_DAYS,
)


def _check_deadline_signal(date_str, timestamp, text):
    """Evaluate deadline proximity signals."""
    signals = []
    points = 0
    lowered = text.lower()

    if "today" in lowered:
        signals.append("deadline_today")
        points += PRIORITY_SCORE_WEIGHTS["deadline_today"]
        return signals, points

    if "tomorrow" in lowered:
        signals.append("deadline_due_soon")
        points += PRIORITY_SCORE_WEIGHTS["deadline_due_soon"]
        return signals, points

    if not date_str or date_str == "unresolved":
        return signals, points

    try:
        if isinstance(timestamp, str):
            msg_dt = datetime.fromisoformat(timestamp.replace("Z", ""))
        elif isinstance(timestamp, (datetime, pd.Timestamp)):
            msg_dt = timestamp.to_pydatetime() if hasattr(timestamp, "to_pydatetime") else timestamp
        else:
            msg_dt = None

        if msg_dt is not None:
            deadline_dt = datetime.fromisoformat(date_str).date()
            msg_date = msg_dt.date()
            diff_days = (deadline_dt - msg_date).days

            if diff_days < 0:
                signals.append("deadline_overdue")
                points += PRIORITY_SCORE_WEIGHTS["deadline_overdue"]
            elif diff_days == 0:
                signals.append("deadline_today")
                points += PRIORITY_SCORE_WEIGHTS["deadline_today"]
            elif 0 < diff_days <= DUE_SOON_WINDOW_DAYS:
                signals.append("deadline_due_soon")
                points += PRIORITY_SCORE_WEIGHTS["deadline_due_soon"]
    except Exception:
        pass

    return signals, points


def _check_urgency_signal(text):
    lowered = text.lower()
    for word in HIGH_PRIORITY_WORDS:
        if re.search(r"\b" + re.escape(word) + r"\b", lowered):
            return ["urgent_keyword"], PRIORITY_SCORE_WEIGHTS["urgent_keyword"]
    return [], 0


def _check_sender_signal(sender):
    if not sender:
        return [], 0
    lowered = str(sender).lower()
    for auth in AUTHORITY_SENDER_KEYWORDS:
        if auth in lowered:
            return ["sender_authority"], PRIORITY_SCORE_WEIGHTS["sender_authority"]
    return [], 0


def _check_response_signal(text):
    lowered = text.lower()
    for phrase in RESPONSE_REQUIRED_KEYWORDS:
        if phrase in lowered:
            return ["response_required"], PRIORITY_SCORE_WEIGHTS["response_required"]
    return [], 0


def _build_priority_reason(priority, signals, group_status=None):
    if group_status == "completed":
        return "The referenced task or meeting has already been confirmed as completed in the message history."
    if group_status == "cancelled":
        return "The referenced task or meeting has been cancelled and is no longer required."

    reasons = []
    if "deadline_overdue" in signals:
        reasons.append("the deadline has passed / is overdue")
    if "deadline_today" in signals:
        reasons.append("the deadline is today")
    elif "deadline_due_soon" in signals:
        reasons.append("the deadline is imminent (due tomorrow or within 2 days)")

    if "urgent_keyword" in signals or "urgent_follow_up" in signals:
        reasons.append("it was explicitly marked as urgent")

    if "sender_authority" in signals:
        reasons.append("it originates from leadership/management")

    if "sensitive_information_linked" in signals:
        reasons.append("it contains linked sensitive data requiring protection")

    if "response_required" in signals:
        reasons.append("a direct response or confirmation is required")

    if "deadline_updated_by_later_message" in signals:
        reasons.append("a follow-up message advanced the deadline")

    if not reasons:
        return "Standard priority: routine item with no urgent indicators or imminent deadlines."

    joined = ", ".join(reasons)
    return f"Assigned {priority} priority because {joined}."


def evaluate_priorities(tasks_df, messages_df, sensitive_df=None, groups_df=None):
    """
    Evaluate priority for every extracted task and actionable message.
    Returns a DataFrame with columns:
    [message_id, item_id, priority, reason, signals, confidence]
    """
    if tasks_df.empty and messages_df.empty:
        return pd.DataFrame(
            columns=[
                "message_id",
                "item_id",
                "priority",
                "reason",
                "signals",
                "confidence",
            ]
        )

    # Build sensitive lookup: message_id -> bool
    sensitive_mids = set()
    if sensitive_df is not None and not sensitive_df.empty:
        sensitive_mids = set(sensitive_df["message_id"].astype(str).str.strip())

    # Build group lookup: message_id -> group record
    group_map = {}
    if groups_df is not None and not groups_df.empty:
        for _, group in groups_df.iterrows():
            for mid in group.get("related_message_ids", []):
                group_map[str(mid).strip()] = group.to_dict()

    # Message map for quick metadata lookup
    msg_map = {}
    for _, row in messages_df.iterrows():
        mid = str(row["message_id"]).strip()
        msg_map[mid] = row

    results = []

    # If tasks exist, evaluate each task item
    if not tasks_df.empty:
        for _, task in tasks_df.iterrows():
            mid = str(task.get("source_message_id", task.get("message_id"))).strip()
            item_id = str(task.get("item_id", f"TASK_{len(results)+1:03d}"))
            msg_row = msg_map.get(mid, {})

            text = str(task.get("description", msg_row.get("message", "")))
            date_str = str(task.get("date_or_deadline", "unresolved"))
            timestamp = msg_row.get("timestamp")
            sender = msg_row.get("sender", "")

            score = 0
            signals = []

            # 1. Deadline Proximity
            d_sigs, d_pts = _check_deadline_signal(date_str, timestamp, text)
            signals.extend(d_sigs)
            score += d_pts

            # 2. Urgency Keywords
            u_sigs, u_pts = _check_urgency_signal(text)
            signals.extend(u_sigs)
            score += u_pts

            # 3. Sender Authority
            s_sigs, s_pts = _check_sender_signal(sender)
            signals.extend(s_sigs)
            score += s_pts

            # 4. Response Required
            r_sigs, r_pts = _check_response_signal(text)
            signals.extend(r_sigs)
            score += r_pts

            # 5. Sensitive Information Linked
            if mid in sensitive_mids:
                signals.append("sensitive_information_linked")
                score += PRIORITY_SCORE_WEIGHTS["sensitive_information_linked"]

            # 6. Group Context & Thread Updates
            group_info = group_map.get(mid)
            group_status = None
            if group_info:
                group_status = group_info.get("status")
                if group_status == "completed":
                    signals.append("group_status_completed")
                    score += PRIORITY_SCORE_WEIGHTS["group_status_completed"]
                elif group_status == "cancelled":
                    signals.append("group_status_cancelled")
                    score += PRIORITY_SCORE_WEIGHTS["group_status_cancelled"]
                elif group_info.get("deadline_changed"):
                    signals.append("deadline_updated_by_later_message")
                    score += PRIORITY_SCORE_WEIGHTS["deadline_updated_by_later_message"]
                elif group_info.get("conflicting"):
                    signals.append("conflicting_deadline_information")
                    score += PRIORITY_SCORE_WEIGHTS["conflicting_deadline_information"]

            # Determine Priority Level
            priority = PRIORITY_DEFAULT_LEVEL
            for threshold, level in PRIORITY_SCORE_THRESHOLDS:
                if score >= threshold:
                    priority = level
                    break

            if group_status in ("completed", "cancelled"):
                priority = "low"

            reason = _build_priority_reason(priority, signals, group_status)

            # Confidence calculation
            confidence = 0.85
            if signals:
                confidence = min(0.98, 0.85 + (len(signals) * 0.03))
            if group_status == "unclear":
                confidence = max(0.70, confidence - 0.15)
            confidence = round(confidence, 2)

            results.append(
                {
                    "message_id": mid,
                    "item_id": item_id,
                    "priority": priority,
                    "reason": reason,
                    "signals": signals,
                    "confidence": confidence,
                    "score": score,
                }
            )

    return pd.DataFrame(results)
