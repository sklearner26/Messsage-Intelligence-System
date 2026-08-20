import re
from dataclasses import dataclass

from config import (
    MASK_LABEL,
    SENSITIVE_RISK_LEVEL,
    SENSITIVE_RECOMMENDED_ACTION,
)


@dataclass
class Detection:
    sensitive_type: str
    start: int
    end: int
    mask_label: str
    detection_reason: str


FLAGS = re.IGNORECASE


DETECTORS = [
    (
        "PASSWORD",
        re.compile(
            r"\b(?:temporary\s+password|password|passwd|pwd|passcode)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([^\s,.;!?]+)",
            FLAGS,
        ),
        "Password value detected after a password-related keyword.",
    ),
    (
        "OTP",
        re.compile(
            r"\b(?:fictional\s+otp|new\s+otp|otp|one[- ]time password|verification code)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"(\d{4,8}(?:-[A-Za-z0-9]+)?)\b",
            FLAGS,
        ),
        "One-time password or verification code detected.",
    ),
    (
        "PIN",
        re.compile(
            r"\b(?:pin|pin number|security pin)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"(\d{4,8})\b",
            FLAGS,
        ),
        "PIN detected after a PIN-related keyword.",
    ),
    (
        "RECOVERY_CODE",
        re.compile(
            r"\b(?:save\s+recovery\s+code|account\s+recovery\s+code|recovery\s+code)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([A-Za-z0-9][A-Za-z0-9_-]{3,40})",
            FLAGS,
        ),
        "Recovery code detected.",
    ),
    (
        "AUTH_TOKEN",
        re.compile(
            r"\b(?:integration\s+token|access\s+token|temporary\s+access\s+token|"
            r"authentication\s+token|auth\s+token|bearer\s+token|api[_ -]?key)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([A-Za-z0-9_.:/+=-]{6,100})"
            r"|"
            r"\b(tok_[A-Za-z0-9_-]+)\b",
            FLAGS,
        ),
        "Authentication token or API key detected.",
    ),
    (
        "BANK_ACCOUNT",
        re.compile(
            r"\b(?:sample\s+bank\s+account|bank\s+account(?:\s+number)?)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"(\d{8,20}(?:-[A-Za-z0-9]+)?)\b",
            FLAGS,
        ),
        "Bank account number detected.",
    ),
    (
        "CREDIT_CARD",
        re.compile(
            r"\b(?:card\s+number|credit\s+card|test\s+card(?:\s+number)?)\s*(?:is|=|:|-)?\s*"
            r"((?:\d{4}[ -]){3}\d{4}(?:-[A-Za-z0-9]+)?|\d{13,19}(?:-[A-Za-z0-9]+)?)"
            r"|"
            r"(?<!\d)((?:\d{4}[ -]){3}\d{4}(?:-[A-Za-z0-9]+)?)(?!\d)",
            FLAGS,
        ),
        "Payment card number detected.",
    ),
    (
        "IDENTIFICATION_NUMBER",
        re.compile(
            r"\b(?:fictional\s+id(?:\s+number)?|identification\s+number|"
            r"identification\s+id|id\s+number)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([A-Za-z0-9][A-Za-z0-9_-]{3,40})",
            FLAGS,
        ),
        "Identification number detected.",
    ),
    (
        "EMAIL_ADDRESS",
        re.compile(
            r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
        ),
        "Email address detected.",
    ),
    (
        "PHONE_NUMBER",
        re.compile(
            r"\b(?:contact(?:\s+me)?\s+on|call(?:\s+me)?\s+on|phone(?:\s+number)?|mobile(?:\s+number)?)\b\s*(?:is|=|:|-)?\s*"
            r"(\+?\d{1,4}[-\s]?\d{4,5}[-\s]?\d{4,5}(?:-[A-Za-z0-9]+)?|\d{10}(?:-[A-Za-z0-9]+)?)"
            r"|"
            r"(?<!\d)((?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?:-[A-Za-z0-9]+)?)(?!\d)",
            FLAGS,
        ),
        "Phone number detected.",
    ),
    (
        "PRIVATE_ADDRESS",
        re.compile(
            r"\b(?:deliver(?:\s+the\s+demo\s+device|\s+it)?\s+to|home\s+address|private\s+address|"
            r"my\s+address|address)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"(\d{1,4}\s+[A-Za-z0-9\s,.-]+(?:Road|Street|Avenue|Lane|Nagar|Colony|Park|Chennai|Delhi|Mumbai|Bangalore)[A-Za-z0-9\s,.-]*)",
            FLAGS,
        ),
        "Private address detected.",
    ),
]


def detect_sensitive(message):
    if not message:
        return []

    candidates = []

    for entity_type, pattern, reason in DETECTORS:
        for match in pattern.finditer(message):
            # Find the active captured group or full match
            start, end = -1, -1
            for g_idx in range(1, match.lastindex + 1 if match.lastindex else 1):
                if match.group(g_idx) is not None:
                    start, end = match.span(g_idx)
                    break
            if start == -1 or start >= end:
                start, end = match.span()

            if start >= end:
                continue

            candidates.append((start, end, entity_type, reason))

    accepted = []

    # Sort by longest match first to give preference to more specific patterns
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    for start, end, entity_type, reason in candidates:
        overlap = any(
            not (end <= old_start or start >= old_end)
            for old_start, old_end, _, _ in accepted
        )
        if not overlap:
            accepted.append((start, end, entity_type, reason))

    accepted.sort(key=lambda x: x[0])

    return [
        Detection(
            sensitive_type=entity_type,
            start=start,
            end=end,
            mask_label=MASK_LABEL.get(
                entity_type,
                "[SENSITIVE_REDACTED]",
            ),
            detection_reason=reason,
        )
        for start, end, entity_type, reason in accepted
    ]


def mask_message(message, detections):
    if not detections:
        return message

    result = []
    cursor = 0

    for detection in sorted(
        detections,
        key=lambda item: item.start,
    ):
        result.append(message[cursor : detection.start])
        result.append(detection.mask_label)
        cursor = detection.end

    result.append(message[cursor:])
    return "".join(result)


def risk_level_for(sensitive_type):
    return SENSITIVE_RISK_LEVEL.get(
        sensitive_type,
        "MEDIUM",
    )


def recommended_action_for(sensitive_type):
    return SENSITIVE_RECOMMENDED_ACTION.get(
        sensitive_type,
        "ask_for_confirmation",
    )


def highest_risk(detections):
    if not detections:
        return "LOW"

    ranking = {
        "HIGH": 3,
        "MEDIUM": 2,
        "LOW": 1,
    }

    return max(
        (
            risk_level_for(detection.sensitive_type)
            for detection in detections
        ),
        key=lambda value: ranking[value],
    )