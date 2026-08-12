import numpy as np
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    CATEGORIES,
    CATEGORY_DESCRIPTIONS,
)


class TfidfPrototypeClassifier:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
        )

        self.prototype_texts = [
            CATEGORY_DESCRIPTIONS[category]
            for category in CATEGORIES
        ]

        self.matrix = self.vectorizer.fit_transform(
            self.prototype_texts
        )

    def predict(self, message):

        vector = self.vectorizer.transform(
            [message]
        )

        scores = cosine_similarity(
            vector,
            self.matrix,
        )[0]

        index = int(
            np.argmax(scores)
        )

        category = CATEGORIES[index]

        return {
            "category": category,

            "confidence_score": round(
                float(scores[index]),
                4,
            ),

            "scores": {
                category_name: round(
                    float(score),
                    4,
                )
                for category_name, score in zip(
                    CATEGORIES,
                    scores,
                )
            },

            "reason": (
                "The message has the highest "
                "TF-IDF cosine similarity with "
                f"the '{category}' category "
                "description."
            ),
        }


@st.cache_resource(
    show_spinner="Loading classification model..."
)
def load_zero_shot_model():

    from transformers import pipeline

    device = (
        0
        if _has_cuda()
        else -1
    )

    return pipeline(
        "zero-shot-classification",

        model=(
            "MoritzLaurer/"
            "deberta-v3-base-zeroshot-v2.0"
        ),

        device=device,
    )


def _has_cuda():

    try:
        import torch

        return torch.cuda.is_available()

    except Exception:
        return False


def _zero_shot_labels():

    return [
        CATEGORY_DESCRIPTIONS[category]
        for category in CATEGORIES
    ]

def _description_to_category(
    description
):

    for category in CATEGORIES:

        if (
            CATEGORY_DESCRIPTIONS[category]
            == description
        ):
            return category

    return "General Information"


def classify_zero_shot_batch(
    messages,
    classifier,
    batch_size=8,
):

    if not messages:
        return []

    results = classifier(
        messages,

        candidate_labels=(
            _zero_shot_labels()
        ),

        multi_label=False,

        batch_size=batch_size,
    )

    output = []

    for result in results:

        labels = result["labels"]

        scores = result["scores"]

        category = (
            _description_to_category(
                labels[0]
            )
        )

        score_map = {
            _description_to_category(
                label
            ): round(
                float(score),
                4,
            )

            for label, score in zip(
                labels,
                scores,
            )
        }

        output.append(
            {
                "category": category,

                "confidence_score": round(
                    float(scores[0]),
                    4,
                ),

                "scores": score_map,

                "reason": (
                    "The zero-shot transformer "
                    "assigned the highest semantic "
                    "score to this category."
                ),
            }
        )

    return output