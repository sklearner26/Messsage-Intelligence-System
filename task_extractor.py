import re
from dataclasses import dataclass
from datetime import timedelta

import dateparser

from config import (
    MEETING_EVENT_KEYWORDS,
    TASK_KEYWORDS,
    REMINDER_KEYWORDS,
)


@dataclass
class ExtractedItem:
    item_type: str
    title: str
    description: str
    date_or_deadline: str
    time: str
    person: str
    extraction_reason: str


TIME_12H = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(AM|PM)\b",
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
    r"\b(?:next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)

NAME_AFTER_ACTION = re.compile(
    r"\b(?:call|contact|ask|tell|email|message|reach out to|assign to|assigned to|send\s+the\s+[A-Za-z0-9_ -]+\s+to|send\s+to)\s+([A-Z][a-z]+)\b",
    re.I,
)

NAME_BEFORE_ACTION = re.compile(
    r"\b([A-Z][a-z]+)\s+(?:asked|said|mentioned|requested|confirmed|scheduled|assigned|suggested)\b"
)

NON_PERSON_WORDS = {
    "today", "tomorrow", "yesterday", "next", "this", "that", "all", "our", "your",
    "please", "the", "new", "fyi", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "meeting", "event", "task", "session", "update",
    "details", "reminder", "review", "dinner", "lunch", "breakfast", "file", "document",
    "portal", "library", "cafeteria", "auditorium", "zoom", "meet", "room", "office"
}

KNOWN_PEOPLE = [
    "Aarav",
    "Ananya",
    "Ishaan",
    "Kabir",
    "Maya",
    "Meera",
    "Neha",
    "Rohan",
    "Tara",
    "Vikram",
    "Rahul",
]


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
        return f"{int(match.group(1)):02d}:{match.group(2)}"

    return None


def _find_date(text, timestamp):
    match = DATE_ISO.search(text)
    if match:
        return (
            match.group(0),
            "An explicit ISO date was found.",
        )

    match = RELATIVE.search(text)
    if match and timestamp is not None and str(timestamp) != "NaT":
        try:
            word = match.group(1).lower()
            delta = 1 if word == "tomorrow" else 0
            date = (timestamp + timedelta(days=delta)).date().isoformat()
            return (
                date,
                f"The relative date '{word}' was resolved using the message timestamp.",
            )
        except Exception:
            pass

    match = WEEKDAY.search(text)
    if match and timestamp is not None and str(timestamp) != "NaT":
        try:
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
                    "A weekday expression was resolved using the message timestamp.",
                )
        except Exception:
            pass

    if re.search(r"\b(sometime|soon|later|eventually)\b", text, re.I):
        return (
            None,
            "The date expression is too vague to resolve safely.",
        )

    return (
        None,
        "No reliable date was found.",
    )


def _find_person(text, sender=None):
    # 1. Check for any known team member mentioned in the text (e.g. "Maya asked", "call Maya")
    for person in KNOWN_PEOPLE:
        if re.search(r"\b" + re.escape(person) + r"\b", text, re.IGNORECASE):
            return person

    # 2. Check person named before action (e.g. "Maya asked whether...", "Rohan confirmed")
    match2 = NAME_BEFORE_ACTION.search(text)
    if match2:
        candidate = match2.group(1).strip()
        if candidate.lower() not in NON_PERSON_WORDS:
            return candidate

    # 3. Check direct person named after action (e.g. "call Maya", "send OTP to Rahul")
    match = NAME_AFTER_ACTION.search(text)
    if match:
        candidate = match.group(1).strip()
        if candidate.lower() not in NON_PERSON_WORDS:
            return candidate

    # 4. Fallback to sender if sender is a valid person/role
    if sender and str(sender).strip() not in (
        "", "nan", "None", "Unknown Sender", "Private Message", "General Updates", "Promotions"
    ):
        return str(sender).strip()

    return "unresolved"


def _is_meeting(text):
    lowered = text.lower()
    return any(
        re.search(r"\b" + re.escape(keyword) + r"\b", lowered)
        for keyword in MEETING_EVENT_KEYWORDS
    )


def _is_task(text):
    lowered = text.lower()
    return any(
        re.search(r"\b" + re.escape(keyword) + r"\b", lowered)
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
    sender=None,
):
    item_type = _determine_type(message)

    if item_type is None:
        return []

    date_value, date_reason = _find_date(
        message,
        timestamp,
    )

    time_value = _find_time(message)
    person = _find_person(message, sender=sender)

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
        f"Detected as a {item_type} using local keyword/context rules. "
        + date_reason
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
            extraction_reason=reason,
        )
    ]