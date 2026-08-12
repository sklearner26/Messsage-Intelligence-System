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


def process_messages(
    dataframe,
    method,
    batch_size=16,
    progress_callback=None,
):
    """
    Process messages using:

    1. Local deterministic PII detection + masking
    2. TF-IDF or Zero-Shot classification
    3. Task / event extraction

    Security rule:
    The original message is NEVER included in any returned result.
    Only the masked message may be stored.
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
        raise ValueError(
            f"Unsupported classification method: {method}"
        )

    total = len(dataframe)

    for start in range(
        0,
        total,
        batch_size,
    ):
        batch = dataframe.iloc[
            start:start + batch_size
        ]

        masked_messages = []
        pii_data = []

        for _, row in batch.iterrows():

            original_message = str(
                row["message"]
            )

            detections = detect_sensitive(
                original_message
            )

            masked = mask_message(
                original_message,
                detections,
            )

            masked_messages.append(masked)
            pii_data.append(detections)


        if method == "Zero-Shot Transformer":

            predictions = classify_zero_shot_batch(
                masked_messages,
                zero_shot,
            )

        else:

            predictions = [
                tfidf.predict(message)
                for message in masked_messages
            ]

        for index, (_, row) in enumerate(
            batch.iterrows()
        ):

            message_id = str(
                row["message_id"]
            )

            timestamp = row["timestamp"]

            masked_message = (
                masked_messages[index]
            )

            detections = pii_data[index]

            prediction = predictions[index]

            if detections:

                prediction = {
                    "category":
                        "Sensitive Information",

                    "confidence_score":
                        None,

                    "scores":
                        {},

                    "reason":
                        (
                            "Sensitive information was "
                            "detected by the local "
                            "deterministic PII detector."
                        ),
                }

            classification_results.append(
                {
                    "message_id":
                        message_id,

                    "category":
                        prediction["category"],

                    "confidence_score":
                        prediction[
                            "confidence_score"
                        ],

                    "reason":
                        prediction["reason"],

                    "masked_message":
                        masked_message,
                }
            )

            for detection in detections:

                sensitive_results.append(
                    {
                        "message_id":
                            message_id,

                        "sensitivity_type":
                            detection.sensitive_type,

                        "risk":
                            risk_level_for(
                                detection.sensitive_type
                            ),

                        "masked_text":
                            masked_message,

                        "recommended_action":
                            recommended_action_for(
                                detection.sensitive_type
                            ),

                        "detection_reason":
                            detection.detection_reason,
                    }
                )

            items = extract_items(
                message_id,
                masked_message,
                timestamp,
            )

            for item in items:

                task_results.append(
                    {
                        "item_id":
                            (
                                f"ITEM_"
                                f"{len(task_results) + 1:03d}"
                            ),

                        "type":
                            item.item_type,

                        "title":
                            item.title,

                        "description":
                            item.description,

                        "date_or_deadline":
                            item.date_or_deadline,

                        "time":
                            item.time,

                        "person":
                            item.person,

                        "priority":
                            item.priority,

                        "source_message_id":
                            message_id,

                        "extraction_reason":
                            item.extraction_reason,
                    }
                )

        if progress_callback:

            processed = min(
                start + len(batch),
                total,
            )

            progress_callback(
                processed,
                total,
            )

    return {
        "classification":
            pd.DataFrame(
                classification_results
            ),

        "tasks_events":
            pd.DataFrame(
                task_results
            ),

        "sensitive":
            pd.DataFrame(
                sensitive_results
            ),
    }