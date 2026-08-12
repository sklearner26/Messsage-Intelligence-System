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
            r"\b(?:password|passwd|pwd|passcode)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([^\s,.;!?]+)",
            FLAGS,
        ),
        "Password value detected after a password-related keyword.",
    ),
    (
        "OTP",
        re.compile(
            r"\b(?:otp|one[- ]time password|verification code)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"(\d{4,8})\b",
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
            r"\b(?:account\s+)?recovery\s+code\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([A-Za-z0-9][A-Za-z0-9_-]{3,40})",
            FLAGS,
        ),
        "Recovery code detected.",
    ),
    (
        "AUTH_TOKEN",
        re.compile(
            r"\b(?:temporary\s+access\s+token|"
            r"access\s+token|authentication\s+token|"
            r"auth\s+token|api[_ -]?key)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([A-Za-z0-9_.:/+=-]{6,100})",
            FLAGS,
        ),
        "Authentication token or API key detected.",
    ),
    (
        "BANK_ACCOUNT",
        re.compile(
            r"\b(?:bank\s+account(?:\s+number)?)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([0-9][0-9 -]{7,28}[0-9])",
            FLAGS,
        ),
        "Bank account number detected.",
    ),
    (
        "CREDIT_CARD",
        re.compile(
            r"(?<!\d)"
            r"((?:\d[ -]?){13,19})"
            r"(?!\d)"
        ),
        "Possible payment card number detected.",
    ),
    (
        "IDENTIFICATION_NUMBER",
        re.compile(
            r"\b(?:identification\s+number|"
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
            r"\b[A-Za-z0-9._%+-]+"
            r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "Email address detected.",
    ),
    (
        "PHONE_NUMBER",
        re.compile(
            r"(?<!\d)"
            r"(?:\+91[\s-]?)?"
            r"[6-9]\d{4}[\s-]?\d{5}"
            r"(?!\d)"
        ),
        "Indian phone number detected.",
    ),
    (
        "PRIVATE_ADDRESS",
        re.compile(
            r"\b(?:home\s+address|private\s+address|"
            r"my\s+address|address)\b"
            r"\s*(?:is|=|:|-)?\s*"
            r"([^.\n]{6,100})",
            FLAGS,
        ),
        "Private address detected after an address-related keyword.",
    ),
]


def _digits_only(value):
    return re.sub(r"\D", "", value)


def _valid_card(value):
    digits = _digits_only(value)

    if not 13 <= len(digits) <= 19:
        return False

    total = 0
    parity = len(digits) % 2

    for index, digit in enumerate(digits):
        number = int(digit)

        if index % 2 == parity:
            number *= 2
            if number > 9:
                number -= 9

        total += number

    return total % 10 == 0


def detect_sensitive(message):
    if not message:
        return []

    candidates = []

    for entity_type, pattern, reason in DETECTORS:
        for match in pattern.finditer(message):

            if entity_type == "CREDIT_CARD":
                value = match.group(1)

                if not _valid_card(value):
                    continue

            start, end = match.span(
                1 if entity_type not in {
                    "EMAIL_ADDRESS",
                    "PHONE_NUMBER",
                    "CREDIT_CARD",
                } else 0
            )

            if start >= end:
                continue

            candidates.append(
                (
                    start,
                    end,
                    entity_type,
                    reason,
                )
            )

    accepted = []

    for start, end, entity_type, reason in candidates:

        overlap = any(
            not (
                end <= old_start
                or start >= old_end
            )
            for old_start, old_end, _, _ in accepted
        )

        if not overlap:
            accepted.append(
                (
                    start,
                    end,
                    entity_type,
                    reason,
                )
            )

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
        result.append(
            message[cursor:detection.start]
        )

        result.append(
            detection.mask_label
        )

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
            risk_level_for(
                detection.sensitive_type
            )
            for detection in detections
        ),
        key=lambda value: ranking[value],
    )