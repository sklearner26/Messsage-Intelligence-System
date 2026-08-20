"""
Unified Configuration for Message Intelligence System.
Defines constants, category descriptions, sensitive data detection rules,
priority scoring parameters, message grouping heuristics, and query assistant settings.
"""

# ---------------------------------------------------------------------------
# Message Categories & Descriptions
# ---------------------------------------------------------------------------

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

SENSITIVE_OVERRIDE_CATEGORY = "Sensitive Information"

# ---------------------------------------------------------------------------
# Sensitive Data Types, Risk Levels, Recommended Actions & Masking
# ---------------------------------------------------------------------------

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
    "IDENTIFICATION_NUMBER": "ask_for_confirmation",
    "PHONE_NUMBER": "ask_for_confirmation",
    "EMAIL_ADDRESS": "safe_to_process_locally",
    "PRIVATE_ADDRESS": "ask_for_confirmation",
}

MASK_LABEL = {
    "PASSWORD": "[PASSWORD_REDACTED]",
    "OTP": "[OTP_REDACTED]",
    "PIN": "[PIN_REDACTED]",
    "RECOVERY_CODE": "[RECOVERY_CODE_REDACTED]",
    "AUTH_TOKEN": "[TOKEN_REDACTED]",
    "BANK_ACCOUNT": "[BANK_ACCOUNT_REDACTED]",
    "CREDIT_CARD": "[CARD_REDACTED]",
    "IDENTIFICATION_NUMBER": "[ID_REDACTED]",
    "PHONE_NUMBER": "[PHONE_REDACTED]",
    "EMAIL_ADDRESS": "[EMAIL_REDACTED]",
    "PRIVATE_ADDRESS": "[ADDRESS_REDACTED]",
}

# ---------------------------------------------------------------------------
# Task & Event Extraction Keywords
# ---------------------------------------------------------------------------

ITEM_TYPES = [
    "task",
    "meeting",
    "event",
    "reminder",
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
    "stand-up",
    "briefing",
    "planning",
    "demo",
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
    "email",
    "upload",
    "test",
    "verify",
    "document",
    "create",
    "measure",
    "validate",
    "compare",
    "back up",
    "backup",
]

REMINDER_KEYWORDS = [
    "reminder",
    "remember",
    "don't forget",
    "do not forget",
    "following up",
    "follow-up",
    "follow up",
    "status request",
]

DEADLINE_KEYWORDS = [
    "deadline",
    "due",
    "by ",
    "before ",
    "until ",
    "extended to",
]

HIGH_PRIORITY_WORDS = [
    "urgent",
    "urgently",
    "important",
    "asap",
    "immediately",
    "critical",
    "high priority",
    "priority",
]

RESPONSE_REQUIRED_KEYWORDS = [
    "confirm",
    "reply",
    "respond",
    "let us know",
    "let me know",
    "please advise",
    "rsvp",
    "share an update",
    "any update",
    "any progress",
]

AUTHORITY_SENDER_KEYWORDS = [
    "lead",
    "manager",
    "director",
    "mentor",
    "admin",
    "hr",
    "operations",
    "finance",
    "principal",
    "head",
    "supervisor",
    "project lead",
    "hr team",
]

# ---------------------------------------------------------------------------
# Priority Scoring Rules & Levels
# ---------------------------------------------------------------------------

PRIORITY_LEVELS = [
    "critical",
    "high",
    "medium",
    "low",
]

DUE_SOON_WINDOW_DAYS = 2

PRIORITY_SCORE_WEIGHTS = {
    "deadline_overdue": 45,
    "deadline_today": 35,
    "deadline_due_soon": 20,
    "urgent_keyword": 30,
    "sensitive_information_linked": 20,
    "response_required": 12,
    "sender_authority": 10,
    "group_status_cancelled": -60,
    "group_status_completed": -55,
    "conflicting_deadline_information": -10,
    "deadline_updated_by_later_message": 15,
}

PRIORITY_SCORE_THRESHOLDS = [
    (40, "critical"),
    (25, "high"),
    (12, "medium"),
]

PRIORITY_DEFAULT_LEVEL = "low"

# ---------------------------------------------------------------------------
# Related-Message Grouping Heuristics
# ---------------------------------------------------------------------------

GROUP_STATUSES = [
    "pending",
    "in progress",
    "completed",
    "rescheduled",
    "cancelled",
    "unclear",
]

GROUP_PREFIX_STRIP_PATTERNS = [
    r"^follow-?up:\s*",
    r"^additional update:\s*",
    r"^update:\s*",
    r"^reminder:\s*",
    r"^reminder[—–-]\s*",
    r"^confirmed:\s*",
    r"^please note that\s+",
    r"^can you share an update on\s+",
    r"^following up on\s+",
    r"^please confirm whether you started to\s+",
    r"^you can cancel\s+",
    r"^cancel\s+",
    r"^new task:\s+",
    r"^a new\s+",
    r"^has the\s+",
    r"^any update on\s+",
    r"^any progress on the item concerning\s+",
    r"^i am referring to our earlier request about\s+",
    r"^the work we discussed about\s+",
    r"^please check the latest status of\s+",
    r"^this is another status request about\s+",
]

GROUP_SUFFIX_STRIP_PATTERNS = [
    r";?\s*is it in progress\??$",
    r";?\s*it is no longer (?:required|needed)\.?$",
    r"\s*has been completed(?: successfully)?\.?$",
    r"\s*was completed(?: successfully)?\.?$",
    r"\s*has been moved to.*$",
    r"\s*is due on.*$",
    r"\s*by \d{4}-\d{2}-\d{2}.*$",
    r"\s*still needs attention\.?$",
    r"\s*been handled yet\??$",
    r"\s*not a new task\.?$",
    r"[?.]+$",
]

GROUP_COMPLETED_PHRASES = [
    "has been completed",
    "completed successfully",
    "submitted successfully",
    "was completed",
    "done successfully",
    "finished successfully",
    "has been submitted",
]

GROUP_CANCELLED_PHRASES = [
    "cancel",
    "cancelled",
    "canceled",
    "no longer needed",
    "no longer required",
]

GROUP_RESCHEDULED_PHRASES = [
    "has been moved to",
    "has moved to",
    "rescheduled",
    "new schedule",
    "stays the same, but the time is now",
    "the time is now",
    "has been extended to",
]

GROUP_CONFLICT_PHRASES = [
    "although the earlier message listed another date",
    "one message says",
    "may be",
    "might already be",
    "not completely sure",
    "cannot confirm",
    "wait for the official update",
    "wait for confirmation",
    "could be",
    "may no longer be",
    "someone probably handled",
]

GROUP_PENDING_PHRASES = [
    "following up",
    "any update",
    "please confirm whether you started",
    "reminder",
    "is it in progress",
    "can you share an update",
    "still needs attention",
    "handled yet",
    "any progress",
]

GROUP_JACCARD_THRESHOLD = 0.40
GROUP_TFIDF_THRESHOLD = 0.28
GROUP_MIN_SIZE = 1

GROUP_LINK_STOPWORDS = {
    "the", "a", "an", "to", "for", "on", "in", "of", "is", "it", "you",
    "your", "our", "we", "i", "please", "share", "update", "updated",
    "following", "confirm", "confirmed", "whether", "started", "cancel",
    "no", "longer", "required", "needed", "additional", "follow", "up",
    "note", "listed", "earlier", "message", "new", "schedule", "moved",
    "done", "still", "may", "might", "already", "not", "sure", "with",
    "and", "or", "be", "was", "were", "has", "have", "been", "at",
    "this", "that", "another", "date", "time", "about", "can", "do",
    "by", "before", "item", "concerning", "referring", "request", "work",
    "discussed", "check", "latest", "status", "handled", "yet",
}

# ---------------------------------------------------------------------------
# Dataset & Column Aliases
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Query Assistant Configuration
# ---------------------------------------------------------------------------

QUERY_ID_ALIASES = ["query_id", "query id", "qid", "id"]
QUERY_TEXT_ALIASES = ["query", "question", "text", "q"]

QUERY_RETRIEVAL_TOP_K = 10
QUERY_MIN_RELEVANCE = 0.05

QUERY_ID_IN_TEXT_PATTERN = r"\b(?:MSG|DEMO)_[A-Za-z0-9]+\b"

# ---------------------------------------------------------------------------
# Processing & Models
# ---------------------------------------------------------------------------

BATCH_SIZE_OPTIONS = [4, 8, 16, 32]
DEFAULT_BATCH_SIZE = 16
CHUNK_SIZE_FOR_UI_UPDATE = 20

ZERO_SHOT_MODEL_NAME = (
    "MoritzLaurer/"
    "deberta-v3-base-zeroshot-v2.0"
)