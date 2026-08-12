import io

import pandas as pd


def dataframe_to_csv(dataframe):
    """Convert a DataFrame to UTF-8 CSV bytes."""

    buffer = io.StringIO()

    dataframe.to_csv(
        buffer,
        index=False,
    )

    return buffer.getvalue().encode(
        "utf-8"
    )


def mandatory_results(
    classification_df,
    mandatory_ids,
):
    """
    Kept only for backward compatibility.

    The application no longer displays a separate
    mandatory-results section. Mandatory IDs are now
    highlighted directly in the result tables.
    """

    if classification_df.empty:
        return classification_df.copy()

    if not mandatory_ids:
        return pd.DataFrame(
            columns=classification_df.columns
        )

    ids = {
        str(value).strip()
        for value in mandatory_ids
    }

    result = classification_df[
        classification_df["message_id"]
        .astype(str)
        .str.strip()
        .isin(ids)
    ].copy()

    return result