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

# 6. Structured Output

The system generates structured results for the different processing stages.

### Classification results

The classification output contains information such as:

```text
message_id
category
confidence_score
reason
```

The original message is not displayed in the classification result.

### Task and event results

The task/event output contains information such as:

```text
item_id
type
title
description
date_or_deadline
time
person
priority
source_message_id
extraction_reason
```

Only the masked version of message content is used when message text needs to be represented.

### Sensitive-information results

Sensitive-information results contain information such as:

```text
message_id
sensitivity_type
risk
masked_text
recommended_action
detection_reason
```

Actual detected sensitive values are not displayed.

---

# 7. Mandatory Message IDs

The application supports an optional mandatory-ID CSV supplied with the dataset.

The mandatory IDs are used to verify that the required messages were included in the processing results.

Mandatory IDs are not shown in a separate results tab.

Instead, matching `message_id` values are highlighted in **green** wherever they appear in the application results.

This keeps the interface focused on the actual processing results while still making the required messages easy to identify during the demonstration.

---

# 8. Assumptions

The implementation makes several practical assumptions:

* The input dataset contains a usable timestamp.
* Message IDs are available and can be normalized to strings.
* The message text is contained in a recognizable message/text/content column.
* The timestamp can be interpreted consistently.
* Sensitive information follows recognizable patterns that can be detected using the implemented rules.
* Task and event information is expressed using recognizable language or keywords.
* Relative dates such as `tomorrow` can be interpreted using the message timestamp.
* Ambiguous information should remain unresolved instead of being guessed.

The system is designed to produce evidence-based results rather than artificially maximize the number of correct predictions.

---

# 9. Limitations

This is a lightweight local processing system, so it has limitations.

### Classification limitations

The TF-IDF classifier relies on similarity between the message and predefined category descriptions.

It may struggle with:

* unusual wording
* short messages
* implicit intent
* messages containing multiple intentions
* categories with overlapping language

The zero-shot transformer provides stronger semantic understanding, but it requires more computational resources and can still produce uncertain classifications.

### Task/Event limitations

The extractor relies primarily on predefined keywords and patterns.

For example:

```text
"Let's catch up sometime next week."
```

does indicate a possible meeting, but the exact date is unclear.

The system therefore avoids creating an artificial date and can return:

```text
date_or_deadline = unresolved
```

Similarly, indirect requests that do not contain the expected task terminology may not be detected.

### Sensitive-information limitations

Regex-based detection is deterministic, but it cannot recognize every possible representation of sensitive information.

For example, an unusual or obfuscated credential may not match the implemented pattern.

Conversely, some normal numeric or textual values can resemble sensitive information and may result in a false positive.

Therefore, the detector should not be considered a complete security or compliance solution.

### Transformer limitations

The zero-shot transformer requires additional memory compared with the TF-IDF approach.

Batch processing reduces memory pressure, but performance still depends on the available hardware.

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

AI development tools were used during the development process for **exploring suitable tools, implementation approaches, and application optimization ideas**.

They were used to explore areas such as:

* suitable local ML approaches
* keyword and alias organization
* predefined category descriptions
* decision-logic organization
* application structure and processing approaches
* optimization considerations for the Streamlit application

The actual message-processing logic is implemented using the application's local tools and techniques, including:

* TF-IDF
* cosine similarity
* local transformer classification
* regular expressions
* predefined keyword logic
* custom extraction logic
* masking logic
* batch processing
* chronological sorting

The sensitive-information detection rules and regular-expression logic were written as part of the custom application logic.

No external LLM or AI API is used to process the uploaded message dataset.

---

# 12. Generated Structured Output Files

The system generates structured CSV outputs for:

* Message classification
* Tasks and events
* Sensitive-information detection

These files can be downloaded directly from the Streamlit application.

**Output files:**

```text
classification_results.csv
task_event_results.csv
sensitive_information_results.csv
```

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
* Sensitive-value masking
* Evidence-based extraction
* Batch processing
* Structured outputs
* Explainable results
* Avoiding fabricated information

Where the available information is insufficient, the system intentionally reports an unresolved result instead of pretending that the missing information was known.
