import pandas as pd

from config import REQUIRED_COLUMNS, COLUMN_ALIASES


def _normalise_column(name):
    return (
        str(name)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def normalise_columns(dataframe):
    original = dataframe.columns.tolist()

    lookup = {
        _normalise_column(column): column
        for column in original
    }

    rename = {}

    for required, aliases in COLUMN_ALIASES.items():

        candidates = [required] + aliases

        for alias in candidates:
            normalised = _normalise_column(alias)

            if normalised in lookup:
                rename[lookup[normalised]] = required
                break

    return dataframe.rename(columns=rename)


def validate_dataset(dataframe):
    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )


def load_messages(uploaded_file):
    dataframe = pd.read_csv(uploaded_file)

    dataframe = normalise_columns(dataframe)

    validate_dataset(dataframe)

    dataframe = dataframe.copy()

    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"],
        errors="coerce",
    )

    dataframe["message_id"] = (
        dataframe["message_id"]
        .astype(str)
        .str.strip()
    )

    dataframe["message"] = (
        dataframe["message"]
        .fillna("")
        .astype(str)
    )

    dataframe["sender"] = (
        dataframe["sender"]
        .fillna("")
        .astype(str)
    )

    dataframe["_original_order"] = range(
        len(dataframe)
    )

    dataframe = dataframe.sort_values(
        ["timestamp", "_original_order"],
        kind="stable",
        na_position="last",
    )

    dataframe = dataframe.drop(
        columns=["_original_order"]
    )

    dataframe = dataframe.reset_index(drop=True)

    return dataframe


def load_mandatory_ids(uploaded_file):
    if uploaded_file is None:
        return []

    dataframe = pd.read_csv(uploaded_file)

    if dataframe.empty:
        return []

    columns = {
        _normalise_column(column): column
        for column in dataframe.columns
    }

    selected = None

    for alias in [
        "message id",
        "message_id",
        "id",
        "msg id",
    ]:
        if alias in columns:
            selected = columns[alias]
            break

    if selected is None:
        selected = dataframe.columns[0]

    return (
        dataframe[selected]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )