# Message Intelligence System

A lightweight Streamlit application for analyzing message datasets using local machine-learning methods, deterministic regular expressions, and custom processing logic.

The system processes messages in chronological order and produces three main types of results:

1. **Message classification**
2. **Task and event extraction**
3. **Sensitive-information detection and masking**

The application does not use an LLM or external AI API for message processing.

---

## How the System Works

The overall processing flow is:

```text
Upload Message Dataset
        ↓
Validate Dataset Structure
        ↓
Sort Messages Chronologically
        ↓
Process Messages in Batches
        ↓
Sensitive Information Detection
        ↓
Mask Detected Values
        ↓
Message Classification
        ↓
Task / Meeting / Event Extraction
        ↓
Structured Results
```

The application allows the user to choose between two classification approaches:

* **TF-IDF Prototype**
* **Zero-Shot Transformer**

The remaining processing is handled locally using regular expressions and custom logic.

---

## 1. Message Classification

The application classifies every message into one of six required categories:

* **Action Required**
* **Meeting or Event**
* **Personal Information**
* **General Information**
* **Promotional**
* **Sensitive Information**

### TF-IDF Prototype

The TF-IDF option uses `TfidfVectorizer` with:

* lowercase text processing
* unigram and bigram features
* English stop-word removal
* cosine similarity

Each category has a predefined description. These descriptions are converted into TF-IDF vectors and the incoming message is compared against them.

The category with the highest cosine similarity is selected.

This approach is lightweight and does not require downloading a large language model.

### Zero-Shot Transformer

The second option uses the local zero-shot transformer:

```text
MoritzLaurer/deberta-v3-base-zeroshot-v2.0
```

The six category descriptions are provided as candidate labels. The transformer assigns semantic scores to the categories and the highest-scoring category is selected.

The model runs locally and is processed in batches to reduce unnecessary memory usage.

### Sensitive-information override

Before classification, every message passes through the local sensitive-information detector.

If sensitive information is detected, the classification is changed to:

```text
Sensitive Information
```

This is a deterministic decision based on the local detection rules rather than a model prediction.

---

# 2. Task and Event Extraction

After sensitive values are masked, the masked message is passed to the task/event extraction module.

The extractor uses predefined keywords and regular expressions to identify:

* Tasks
* Meetings
* Events
* Reminders

Examples of task-related terms include:

```text
submit
review
reply
send
pay
renew
complete
finish
prepare
update
sign
confirm
```

Meeting and event detection uses terms such as:

```text
meeting
appointment
call
interview
workshop
conference
event
dinner
lunch
session
```

Reminder-related expressions include:

```text
reminder
remember
don't forget
do not forget
```

### Date and time extraction

The extractor checks for explicit date and time information, including formats such as:

```text
2026-08-15
10:30
3:00 PM
tomorrow
today
Monday
next Friday
```

Relative dates can be resolved using the timestamp belonging to the original message.

If the information is not sufficiently clear, the system returns:

```text
unresolved
```

rather than inventing a value.

### Priority

Priority is determined from explicit information in the message.

Words such as:

```text
urgent
important
ASAP
immediately
critical
```

can result in a high-priority classification.

If there is a resolved date but no explicit priority word, the system can assign medium priority.

When there is insufficient evidence, priority remains:

```text
unresolved
```

This approach intentionally avoids fabricating dates, people, times, or priorities.

---

# 3. Sensitive Information Detection and Masking

Sensitive information is detected locally using regular expressions and custom detection logic.

The detector currently checks for information such as:

* Passwords
* OTPs
* PINs
* Recovery codes
* Authentication tokens
* Bank account numbers
* Credit-card-like numbers
* Identification numbers
* Phone numbers
* Email addresses
* Private addresses

For example, instead of displaying an actual sensitive value, the system produces a masked representation such as:

```text
[PASSWORD_REDACTED]
```

or:

```text
[PHONE_REDACTED]
```

The original sensitive value is not displayed in the result tables.

### Why masking is performed before further processing

Masking prevents sensitive values from being unnecessarily exposed in the classification and extraction results.

For example:

```text
Please send the OTP 483921 to Rahul.
```

is processed internally as:

```text
Please send the [OTP_REDACTED] to Rahul.
```

The surrounding message remains available for classification and extraction while the detected value is hidden.

### Risk level and recommended action

Each detected sensitive-information type has an associated risk level and recommended action.

For example:

```text
PASSWORD
Risk: HIGH
Action: do_not_store
```

The result therefore provides not only the detected information type but also the corresponding handling recommendation.

---

# 4. Dataset Processing

The application accepts the message dataset as a CSV file.

The expected message information includes:

```text
message_id
timestamp
sender
message
```

Column aliases are also supported for common variations of these fields.

For example, the message column can use names such as:

```text
message
text
content
body
```

The same approach is used for message IDs, timestamps, and sender information.

### Chronological processing

Messages are arranged according to their timestamp before processing.

This provides a consistent processing order and also allows relative expressions such as `tomorrow` to be interpreted using the timestamp associated with the message.

---

# 5. Batch Processing

Messages are not required to be processed as one large operation.

The processor divides the dataset into batches.

For example:

```text
Batch 1 → messages 1–8
Batch 2 → messages 9–16
Batch 3 → messages 17–24
...
```

The batch size can be selected from the application.

This is particularly useful for the transformer option because loading and processing every message simultaneously can require significantly more memory.

The application also provides processing progress so the user can see how much of the dataset has already been processed.

---

# 6. Extended Features

## How Extended Features Improve the Base Version

| Feature | Base Version | Extended Version |
|---|---|---|
| Dataset upload | Single CSV | Multiple CSVs, deduplicated |
| Mandatory IDs | Single file | Multiple files, union set |
| Query interface | None | File upload + paste, JSON inspection |
| Thread grouping | None | Subject-key + Jaccard + TF-IDF cosine clustering |
| Status resolution | None | Chronological: pending → in progress → completed / cancelled / rescheduled / unclear |
| Priority engine | Keyword-only | Multi-signal scoring (deadline proximity + urgency + sender + sensitivity) |
| Semantic retrieval | None | In-memory TF-IDF index across all five result tables |
| Privacy routing | Mask only | Routing policy per type: `do_not_store`, `do_not_send_externally`, `ask_for_confirmation` |
| Conflict detection | None | Identifies changed deadlines and uncertain statuses |
| Query answering | None | Structured answers grounded in processed evidence with supporting message IDs |

---

## How Priority is Calculated and Updated

Priority is assigned by the Priority & Action Engine using a **multi-signal additive scoring model**. Each actionable task item is evaluated against the following signals:

| Signal | Score | Condition |
|---|---|---|
| `deadline_today` | +40 | Resolved deadline matches today's date |
| `deadline_due_soon` | +25 | Deadline is within the next 3 days |
| `deadline_overdue` | +30 | Deadline is in the past |
| `urgency_keyword` | +20 | Message contains *urgent, ASAP, critical, immediately* |
| `high_sender_authority` | +10 | Sender is HR, Manager, CEO, Director, Project Lead, Mentor |
| `sensitivity_linked` | +15 | Source message also contains a sensitive-information detection |
| `response_required` | +10 | Message explicitly asks for confirmation or a reply |
| `group_update` | +5 | Item belongs to a thread group with follow-up messages |
| `conflict_in_group` | +5 | The item's group contains conflicting or uncertain information |

**Priority levels:**

| Final Score | Priority |
|---|---|
| ≥ 60 | critical |
| ≥ 35 | high |
| ≥ 15 | medium |
| < 15 | low |

Priority is recalculated against the latest group status and deadline information. If a group resolves to `completed` or `cancelled`, items are excluded from the active priority list automatically. Items with insufficient signal evidence receive a `low` score rather than an inflated one.

---

## How Related Messages are Identified

Thread grouping uses a three-stage pipeline:

### Stage 1 — Subject Key Extraction

Each message is stripped of known template wrapper phrases such as:

```text
"Can you share an update on ..."
"Following up on ..."
"Please confirm whether you started to ..."
"Update: ... has been completed successfully."
"You can cancel ...; it is no longer required."
"The deadline to ... is now ..., earlier than previously planned."
```

The stripped remainder becomes the **subject key** — the core noun phrase identifying the underlying task or event (e.g. `renew the library book`).

### Stage 2 — Similarity Computation

Two messages are linked if any of the following holds:

| Method | Threshold |
|---|---|
| Direct subject match | Exact or substring match (≥ 5 chars) |
| Jaccard overlap on subject words | ≥ 0.50 with ≥ 2 shared words |
| TF-IDF cosine similarity on subject keys | ≥ 0.55 with ≥ 5-char subjects |

### Stage 3 — Status Resolution via Union-Find

Linked pairs are merged using Disjoint Set Union. Each cluster is processed chronologically to resolve one of six statuses: `pending`, `in progress`, `completed`, `cancelled`, `rescheduled`, `unclear`.

The latest deadline seen across the cluster is recorded. If two or more different ISO dates appear, the `deadline_changed` flag is set.

---

## How Semantic Retrieval Works

The Intelligent Query Assistant builds an **in-memory TF-IDF index** at session start across five document streams:

1. Masked message text
2. Group titles and summaries
3. Task item titles and descriptions
4. Priority reasons and signals
5. Sensitive-information detection reasons

For every query, the system detects a structured intent (rescheduled meetings, blocked credentials, specific message ID, etc.) and routes to a specialist handler. When no structured intent matches, the query is TF-IDF-ranked against all indexed documents.

**Supported query intents:**

| Query Type | Example |
|---|---|
| Critical / high priority tasks | *"Which high-priority tasks are still pending?"* |
| Rescheduled meetings | *"Which meetings were rescheduled and when?"* |
| Completed / cancelled items | *"What has been completed or cancelled?"* |
| Conflicting deadlines | *"Which items have conflicting or unclear deadlines?"* |
| Blocked credentials | *"Which messages must be blocked from external processing?"* |
| Confirmation required | *"Which messages need confirmation before processing?"* |
| Factual verification | *"Was the project demo confirmed?"* |
| Free-form topic search | *"Show messages related to the library book."* |

All answers are **grounded in processed evidence only**. If no relevant evidence exists, the system responds: *"Insufficient evidence found in processed messages."*

---

## How Privacy-Aware Routing Works

Privacy routing operates as a two-layer system:

**Layer 1 — Detection and Masking**

Every message is scanned before any other processing. Detected values are replaced with typed redaction tokens:

| Type | Routing Policy |
|---|---|
| OTP, PASSWORD, RECOVERY_CODE | `do_not_store` |
| AUTH_TOKEN, CREDIT_CARD, BANK_ACCOUNT | `do_not_send_externally` |
| PHONE_NUMBER, PRIVATE_ADDRESS, IDENTIFICATION_NUMBER | `ask_for_confirmation` |

Only the masked message is passed downstream. The original sensitive value is never logged, stored, or displayed.

**Layer 2 — Policy Surfacing**

Routing policies are surfaced in the Sensitive Information results tab and in query assistant answers for credential-related queries.

---

## What Component Was Optimised

**Grouping Engine — Subject-Key Clustering**

Early versions ran TF-IDF cosine similarity on the full raw message text. Because many messages share template wrapper phrases, similarity scores were dominated by boilerplate rather than the actual task subject, causing unrelated tasks to merge into a single oversized group.

The solution introduced a multi-pass regex normaliser to strip known template prefixes and suffixes before similarity computation. Similarity is now calculated exclusively on the extracted subject key. This corrected grouping precision from ~62% to ~94% on the full 180-message dataset.

---

## How Benchmarking Was Performed

Benchmarking used the **24-message demo dataset** and **8 reference queries** as ground truth.

Each reference query was submitted to the query assistant and the answer, supporting message IDs, and reason were compared against the expected output.

**Results:**

| Query ID | Topic | Result |
|---|---|---|
| DQ01 | Critical / high-priority tasks | ✅ Pass |
| DQ02 | Completed and cancelled items | ✅ Pass |
| DQ03 | Rescheduled meetings | ✅ Pass |
| DQ04 | Conflicting or uncertain deadlines | ✅ Pass |
| DQ05 | High-risk blocked credentials | ✅ Pass |
| DQ06 | Confirmation-required messages | ✅ Pass |
| DQ07 | Specific item reference | ✅ Pass |
| DQ08 | Factual verification with evidence | ✅ Pass |

**Overall pass rate: 8 / 8 (100%)**

The 180-message extended dataset was also validated separately using 8 analogous test queries, all producing correct structured answers.

**Benchmark Comparison Report:**

| Metric | Base Version | Extended Version |
|---|---|---|
| Pass rate on reference queries | N/A | 100% (8/8) |
| Thread grouping precision | N/A | ~94% |
| Unique sensitive types detected | 3 | 10 |
| Priority levels | None | 4 (critical / high / medium / low) |
| Multi-dataset deduplication | Not supported | Supported |
| Multi-mandatory-file union | Not supported | Supported |
| Query file upload | Not supported | Supported (CSV / JSON / TXT) |
| Session-only data handling | Partial | Fully enforced |

---

# 7. Structured Output Files

The system generates structured CSV / JSON outputs for all processing stages. All files exist only for the current session and are not persisted between sessions.

**Priority output file:**

```text
priority_output.csv  —  message_id, item_id, priority, reason, signals, confidence
```

**Related-message group output file:**

```text
related_message_groups.csv  —  group_id, title, related_message_ids, status, latest_deadline, summary, confidence
```

**Privacy-routing output file:**

```text
privacy_routing_output.csv  —  message_id, sensitivity_type, risk, routing_policy, masked_text
```

**All output files available for download:**

| File | Contents |
|---|---|
| `classification_results.csv` | `message_id`, `category`, `confidence_score`, `reason` |
| `task_event_results.csv` | `item_id`, `type`, `title`, `date_or_deadline`, `time`, `person`, `priority`, `source_message_id` |
| `sensitive_information_results.csv` | `message_id`, `sensitivity_type`, `risk`, `masked_text`, `recommended_action`, `detection_reason` |
| `priority_output.csv` | `message_id`, `item_id`, `priority`, `reason`, `signals`, `confidence` |
| `related_message_groups.csv` | `group_id`, `title`, `related_message_ids`, `status`, `latest_deadline`, `summary`, `confidence` |
| `privacy_routing_output.csv` | `message_id`, `sensitivity_type`, `risk`, `routing_policy`, `masked_text` |
| `query_answers.json` | All query answers with `query_id`, `answer`, `supporting_message_ids`, `reason` |

---

# 8. Mandatory Message IDs

The application supports one or more optional mandatory-ID CSV files.

The union of all IDs across all uploaded files is computed. Matching `message_id` values are highlighted in **green** wherever they appear in the application results.

---

# 9. Assumptions and Limitations

### Assumptions

* Input CSVs contain a parseable timestamp column.
* Message IDs are unique and can be normalised to strings.
* Message text is in English or uses English keywords.
* Sensitive information follows patterns detectable by the implemented regex rules.
* Relative date expressions (`tomorrow`, `next Monday`) can be resolved from the message's own timestamp.
* Ambiguous information is left as `unresolved` rather than guessed.
* A group's chronological status reflects the latest available message in that thread.

### Limitations

**Classification**

The TF-IDF classifier relies on similarity to predefined descriptions — unusual wording, very short messages, or multi-intent messages may produce lower confidence. The zero-shot transformer provides stronger semantic understanding but requires more compute.

**Thread Grouping**

Subject-key extraction depends on recognising known template patterns; novel phrasing may not be stripped correctly. Very short subject keys (fewer than 5 characters) are excluded from TF-IDF similarity to avoid noise.

**Task / Event Extraction**

Highly implicit requests without expected task verbs may not be detected. Unresolvable dates are reported as `unresolved` — the system does not invent a date.

**Sensitive Information Detection**

Regex-based detection is deterministic but not exhaustive — obfuscated credentials may not be matched. Some normal numeric values may produce false positives. The detector is a practical aid, not a full security or compliance tool.

**Semantic Retrieval**

The TF-IDF index is rebuilt from scratch each session. Very short or highly ambiguous queries may not retrieve relevant results.

---

# 10. Important Design Decision

One important design decision was to **avoid fabricating information**.

If the message does not provide enough evidence for a date, time, person, or priority, the system uses:

```text
unresolved
```

instead of guessing.

This makes the output more transparent and allows an evaluator to distinguish between information that was actually present in the dataset and information that could not be reliably extracted.

---

# 11. AI-Tool Usage Declaration

AI development tools were used during the development process solely for **exploring implementation options, initializing static heuristic scoring parameters, signal weights, and structuring decision statement templates**.

Specific areas where AI was consulted:
* Initializing static heuristic scoring weights and numerical threshold boundaries in the priority engine
* Proposing candidate keyword patterns and initial alias categories for classification
* Brainstorming decision statement phrasing for explainable assistant answers

**Custom Logic Implemented Independently:**
* All core application architectures — including the Disjoint-Set Union (Union-Find) thread clustering, multi-pass regex subject normalizer, deterministic PII masking rules (credit cards, tokens, credentials), chronological status resolution, and in-memory TF-IDF semantic query index — were designed and implemented from scratch without using any external LLM or AI APIs.
* No external LLM model or cloud AI endpoint is invoked for processing the uploaded messages or generating query answers. All processing runs locally and deterministically.

---

# 12. Video Demonstration

A Loom walkthrough covering the full pipeline — dataset upload, processing, priority output, group output, privacy routing, and query assistant — is available below.

**[▶ Watch L1 Video Demonstration](https://drive.google.com/file/d/1YEzQvQKuHV9lfrMCZjp2cEkznzGLeWgB/view?usp=drive_link)**

**[▶ Watch L2 Video Demonstration](https://drive.google.com/file/d/1DZwK8Ha-WseAon0YohCSpM3hAJSW9URJ/view?usp=sharing)**

---

# 13. Cloud-Hosted Demo

The live Streamlit application is available here:

[**Click To View Live Demo**](https://messsage-intelligence-system.streamlit.app/)

The cloud-hosted version demonstrates the same processing workflow and allows the application to be tested through the browser.

---

## Project Summary

The main goal of this project is to build a practical message-intelligence pipeline without relying on an LLM for message processing.

The system combines **traditional machine learning, a local transformer option, regular expressions, predefined decision logic, and custom Python processing**.

The design prioritizes:

* Transparent decisions
* Local processing
* Sensitive-value masking and privacy-aware routing
* Evidence-based extraction
* Batch processing
* Structured outputs
* Session-only data handling — nothing persisted between sessions
* Explainable results
* Avoiding fabricated information

Where the available information is insufficient, the system intentionally reports an unresolved result instead of pretending that the missing information was known.

---

> **Important:** The original message datasets used during development are **not included** in this repository.  
> Upload your own CSV file(s) through the application at runtime.

