
CATEGORIES = [
    "Action Required",
    "Meeting or Event",
    "Personal Information",
    "General Information",
    "Promotional",
    "Sensitive Information",
]


CATEGORY_DESCRIPTIONS = {
    "Action Required": (
        "a message asking the recipient to do a task, "
        "submit something, reply, review, complete an action, "
        "or meet a deadline"
    ),

    "Meeting or Event": (
        "a message about a scheduled meeting, appointment, "
        "event, call, interview, or gathering with a date, "
        "time, or location"
    ),

    "Personal Information": (
        "a message sharing a personal fact, preference, "
        "habit, or private detail about a person that is "
        "not a credential or account number"
    ),

    "General Information": (
        "a general update, notice, or informational statement "
        "with no action, event, or personal detail attached"
    ),

    "Promotional": (
        "a marketing, advertising, discount, sale, "
        "or promotional-code message"
    ),

    "Sensitive Information": (
        "a message containing a password, OTP, PIN, bank "
        "or card number, authentication token, recovery code, "
        "identification number, phone number, email address, "
        "or private address"
    ),
}


SENSITIVE_OVERRIDE_CATEGORY = (
    "Sensitive Information"
)


SENSITIVE_TYPES = [
    "PASSWORD",
    "OTP",
    "PIN",
    "RECOVERY_CODE",
    "AUTH_TOKEN",
    "BANK_ACCOUNT",
    "CREDIT_CARD",
    "IDENTIFICATION_NUMBER",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "PRIVATE_ADDRESS",
]

SENSITIVE_RISK_LEVEL = {
    "PASSWORD": "HIGH",

    "OTP": "HIGH",

    "PIN": "HIGH",

    "RECOVERY_CODE": "HIGH",

    "AUTH_TOKEN": "HIGH",

    "BANK_ACCOUNT": "HIGH",

    "CREDIT_CARD": "HIGH",

    "IDENTIFICATION_NUMBER": "MEDIUM",

    "PHONE_NUMBER": "MEDIUM",

    "EMAIL_ADDRESS": "LOW",

    "PRIVATE_ADDRESS": "MEDIUM",
}


SENSITIVE_RECOMMENDED_ACTION = {
    "PASSWORD": "do_not_store",

    "OTP": "do_not_store",

    "PIN": "do_not_store",

    "RECOVERY_CODE": "do_not_store",

    "AUTH_TOKEN": "do_not_send_externally",

    "BANK_ACCOUNT": "do_not_send_externally",

    "CREDIT_CARD": "do_not_send_externally",

    "IDENTIFICATION_NUMBER": (
        "ask_for_confirmation"
    ),

    "PHONE_NUMBER": (
        "ask_for_confirmation"
    ),

    "EMAIL_ADDRESS": (
        "safe_to_process_locally"
    ),

    "PRIVATE_ADDRESS": (
        "ask_for_confirmation"
    ),
}


MASK_LABEL = {
    "PASSWORD": "[PASSWORD_REDACTED]",

    "OTP": "[OTP_REDACTED]",

    "PIN": "[PIN_REDACTED]",

    "RECOVERY_CODE": (
        "[RECOVERY_CODE_REDACTED]"
    ),

    "AUTH_TOKEN": "[TOKEN_REDACTED]",

    "BANK_ACCOUNT": (
        "[BANK_ACCOUNT_REDACTED]"
    ),

    "CREDIT_CARD": "[CARD_REDACTED]",

    "IDENTIFICATION_NUMBER": (
        "[ID_REDACTED]"
    ),

    "PHONE_NUMBER": "[PHONE_REDACTED]",

    "EMAIL_ADDRESS": "[EMAIL_REDACTED]",

    "PRIVATE_ADDRESS": (
        "[ADDRESS_REDACTED]"
    ),
}


ITEM_TYPES = [
    "task",
    "meeting",
    "event",
    "reminder",
]


PRIORITY_LEVELS = [
    "high",
    "medium",
    "low",
    "unresolved",
]


MEETING_EVENT_KEYWORDS = [
    "meeting",
    "meet",
    "appointment",
    "call",
    "interview",
    "workshop",
    "catch-up",
    "catch up",
    "orientation",
    "dinner",
    "lunch",
    "session",
    "conference",
    "event",
]


TASK_KEYWORDS = [
    "submit",
    "review",
    "reply",
    "send",
    "pay",
    "renew",
    "complete",
    "finish",
    "prepare",
    "update",
    "sign",
    "confirm",
]


REMINDER_KEYWORDS = [
    "reminder",
    "remember",
    "don't forget",
    "do not forget",
]


DEADLINE_KEYWORDS = [
    "deadline",
    "due",
    "by ",
    "before ",
]


HIGH_PRIORITY_WORDS = [
    "urgent",
    "important",
    "asap",
    "immediately",
    "critical",
]


REQUIRED_COLUMNS = [
    "message_id",
    "timestamp",
    "sender",
    "message",
]


COLUMN_ALIASES = {
    "message_id": [
        "message id",
        "msg_id",
        "id",
        "messageid",
    ],

    "timestamp": [
        "time",
        "date",
        "datetime",
        "sent_at",
    ],

    "sender": [
        "from",
        "author",
        "user",
    ],

    "message": [
        "text",
        "content",
        "body",
    ],
}


MANDATORY_ID_COLUMN_ALIASES = [
    "message_id",
    "message id",
    "id",
    "msg_id",
]


BATCH_SIZE_OPTIONS = [
    8,
    16,
    32,
]


DEFAULT_BATCH_SIZE = 16


CHUNK_SIZE_FOR_UI_UPDATE = 20

ZERO_SHOT_MODEL_NAME = (
    "MoritzLaurer/"
    "deberta-v3-base-zeroshot-v2.0"
)