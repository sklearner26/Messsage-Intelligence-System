import re
from dataclasses import dataclass
from datetime import timedelta

import dateparser

from config import (
    MEETING_EVENT_KEYWORDS,
    TASK_KEYWORDS,
    REMINDER_KEYWORDS,
    HIGH_PRIORITY_WORDS,
)


@dataclass
class ExtractedItem:
    item_type: str
    title: str
    description: str
    date_or_deadline: str
    time: str
    person: str
    priority: str
    extraction_reason: str


TIME_12H = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*"
    r"(AM|PM)\b",
    re.I,
)

TIME_24H = re.compile(
    r"\b([01]?\d|2[0-3]):([0-5]\d)\b"
)

DATE_ISO = re.compile(
    r"\b20\d{2}-\d{2}-\d{2}\b"
)

RELATIVE = re.compile(
    r"\b(today|tomorrow)\b",
    re.I,
)

WEEKDAY = re.compile(
    r"\b(?:next\s+)?"
    r"(monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)\b",
    re.I,
)

NAME_AFTER_ACTION = re.compile(
    r"\b(?:call|contact|ask|tell|email|message)"
    r"\s+([A-Z][a-z]+)\b"
)


def _find_time(text):
    match = TIME_12H.search(text)

    if match:
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        period = match.group(3).lower()

        if period == "pm" and hour != 12:
            hour += 12

        if period == "am" and hour == 12:
            hour = 0

        return f"{hour:02d}:{minute:02d}"

    match = TIME_24H.search(text)

    if match:
        return (
            f"{int(match.group(1)):02d}:"
            f"{match.group(2)}"
        )

    return None


def _find_date(text, timestamp):
    match = DATE_ISO.search(text)

    if match:
        return (
            match.group(0),
            "An explicit ISO date was found.",
        )

    match = RELATIVE.search(text)

    if match and timestamp is not None:

        word = match.group(1).lower()

        delta = (
            1 if word == "tomorrow" else 0
        )

        date = (
            timestamp + timedelta(days=delta)
        ).date().isoformat()

        return (
            date,
            f"The relative date '{word}' "
            "was resolved using the message timestamp.",
        )

    match = WEEKDAY.search(text)

    if match and timestamp is not None:

        parsed = dateparser.parse(
            match.group(0),
            settings={
                "RELATIVE_BASE": timestamp,
                "PREFER_DATES_FROM": "future",
            },
        )

        if parsed:
            return (
                parsed.date().isoformat(),
                "A weekday expression was resolved "
                "using the message timestamp.",
            )

    if re.search(
        r"\b(sometime|soon|later|eventually)\b",
        text,
        re.I,
    ):
        return (
            None,
            "The date expression is too vague "
            "to resolve safely.",
        )

    return (
        None,
        "No reliable date was found.",
    )


def _find_person(text):
    match = NAME_AFTER_ACTION.search(text)

    if match:
        return match.group(1)

    return None


def _priority(text):
    lowered = text.lower()

    for word in HIGH_PRIORITY_WORDS:
        if re.search(
            r"\b" + re.escape(word) + r"\b",
            lowered,
        ):
            return (
                "high",
                f"Priority keyword '{word}' was found.",
            )

    return (
        "unresolved",
        "No explicit priority indicator was found.",
    )


def _is_meeting(text):
    lowered = text.lower()

    scheduled = any(
        phrase in lowered
        for phrase in [
            "scheduled",
            "meeting",
            "appointment",
            "interview",
            "workshop",
            "conference",
            "team call",
            "session",
        ]
    )

    return scheduled


def _is_task(text):
    lowered = text.lower()

    return any(
        re.search(
            r"\b" + re.escape(keyword) + r"\b",
            lowered,
        )
        for keyword in TASK_KEYWORDS
    )


def _is_reminder(text):
    lowered = text.lower()

    return any(
        phrase in lowered
        for phrase in REMINDER_KEYWORDS
    )


def _determine_type(text):
    if _is_meeting(text):
        return "meeting"

    if _is_reminder(text):
        return "reminder"

    if _is_task(text):
        return "task"

    return None


def extract_items(
    message_id,
    message,
    timestamp,
):
    item_type = _determine_type(message)

    if item_type is None:
        return []

    date_value, date_reason = _find_date(
        message,
        timestamp,
    )

    time_value = _find_time(message)

    person = _find_person(message)

    priority, priority_reason = _priority(
        message
    )

    first_sentence = re.split(
        r"[.!?]",
        message,
        maxsplit=1,
    )[0].strip()

    title = first_sentence[:120]

    if len(first_sentence) > 120:
        title += "..."

    description = message.strip()

    reason = (
        f"Detected as a {item_type} using "
        "local keyword/context rules. "
        + date_reason
        + " "
        + priority_reason
    )

    return [
        ExtractedItem(
            item_type=item_type,
            title=title,
            description=description,
            date_or_deadline=(
                date_value
                if date_value
                else "unresolved"
            ),
            time=(
                time_value
                if time_value
                else "unresolved"
            ),
            person=(
                person
                if person
                else "unresolved"
            ),
            priority=priority,
            extraction_reason=reason,
        )
    ]