import pandas as pd

from classifiers import (
    TfidfPrototypeClassifier,
    classify_zero_shot_batch,
    load_zero_shot_model,
)

from pii_detector import (
    detect_sensitive,
    mask_message,
    risk_level_for,
    recommended_action_for,
)

from task_extractor import extract_items
from grouping_engine import group_related_messages
from priority_engine import evaluate_priorities


def process_messages(
    dataframe,
    method,
    batch_size=16,
    progress_callback=None,
):
    """
    Process messages end-to-end:
    1. Local deterministic PII detection + masking
    2. TF-IDF or Zero-Shot classification
    3. Task / event extraction with person and deadline resolution
    4. Related-message grouping (chronological & semantic clustering)
    5. Multi-signal Priority calculation
    """

    classification_results = []
    task_results = []
    sensitive_results = []

    tfidf = None
    zero_shot = None

    if method == "TF-IDF Prototype":
        tfidf = TfidfPrototypeClassifier()
    elif method == "Zero-Shot Transformer":
        zero_shot = load_zero_shot_model()
    else:
        raise ValueError(f"Unsupported classification method: {method}")

    total = len(dataframe)

    for start in range(0, total, batch_size):
        batch = dataframe.iloc[start : start + batch_size]

        masked_messages = []
        pii_data = []

        for _, row in batch.iterrows():
            original_message = str(row["message"])
            detections = detect_sensitive(original_message)
            masked = mask_message(original_message, detections)

            masked_messages.append(masked)
            pii_data.append(detections)

        if method == "Zero-Shot Transformer":
            predictions = classify_zero_shot_batch(
                masked_messages,
                zero_shot,
                batch_size=batch_size,
            )
        else:
            predictions = [
                tfidf.predict(message) for message in masked_messages
            ]

        for index, (_, row) in enumerate(batch.iterrows()):
            message_id = str(row["message_id"]).strip()
            timestamp = row["timestamp"]
            sender = str(row["sender"]).strip()
            masked_message = masked_messages[index]
            detections = pii_data[index]
            prediction = predictions[index]

            if detections:
                prediction = {
                    "category": "Sensitive Information",
                    "confidence_score": 1.0,
                    "scores": {},
                    "reason": (
                        "Sensitive information was detected by the local "
                        "deterministic PII detector."
                    ),
                }

            classification_results.append(
                {
                    "message_id": message_id,
                    "category": prediction["category"],
                    "confidence_score": prediction["confidence_score"],
                    "reason": prediction["reason"],
                    "masked_message": masked_message,
                }
            )

            for detection in detections:
                sensitive_results.append(
                    {
                        "message_id": message_id,
                        "sensitivity_type": detection.sensitive_type,
                        "risk": risk_level_for(detection.sensitive_type),
                        "masked_text": masked_message,
                        "recommended_action": recommended_action_for(
                            detection.sensitive_type
                        ),
                        "detection_reason": detection.detection_reason,
                    }
                )

            items = extract_items(
                message_id,
                masked_message,
                timestamp,
                sender=sender,
            )

            for item in items:
                task_results.append(
                    {
                        "item_id": f"ITEM_{len(task_results) + 1:03d}",
                        "type": item.item_type,
                        "title": item.title,
                        "description": item.description,
                        "date_or_deadline": item.date_or_deadline,
                        "time": item.time,
                        "person": item.person,
                        "source_message_id": message_id,
                        "extraction_reason": item.extraction_reason,
                    }
                )

        if progress_callback:
            processed = min(start + len(batch), total)
            progress_callback(processed, total)

    classification_df = pd.DataFrame(classification_results)
    tasks_df = pd.DataFrame(task_results)
    sensitive_df = pd.DataFrame(sensitive_results)

    # 4. Related-Message Grouping
    groups_df = group_related_messages(
        classification_df,
        dataframe,
        tasks_df,
    )

    # 5. Priority & Action Engine
    priorities_df = evaluate_priorities(
        tasks_df,
        dataframe,
        sensitive_df=sensitive_df,
        groups_df=groups_df,
    )

    # Synchronize priority to tasks_df so both tabs have unified priority values
    if not tasks_df.empty and not priorities_df.empty:
        prio_map = dict(zip(priorities_df["item_id"], priorities_df["priority"]))
        tasks_df["priority"] = tasks_df["item_id"].map(prio_map).fillna("low")
    elif not tasks_df.empty:
        tasks_df["priority"] = "low"

    return {
        "classification": classification_df,
        "tasks_events": tasks_df,
        "sensitive": sensitive_df,
        "groups": groups_df,
        "priorities": priorities_df,
    }