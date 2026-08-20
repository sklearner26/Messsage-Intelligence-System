import io
import json
import pandas as pd


def dataframe_to_csv(dataframe):
    """Convert a DataFrame to UTF-8 CSV bytes."""
    buffer = io.StringIO()
    dataframe.to_csv(
        buffer,
        index=False,
    )
    return buffer.getvalue().encode("utf-8")


def dataframe_to_json(dataframe):
    """Convert a DataFrame to UTF-8 formatted JSON bytes."""
    records = dataframe.to_dict(orient="records")
    return json.dumps(records, indent=2, default=str).encode("utf-8")


def queries_to_json(query_results):
    """Convert query answer list to UTF-8 formatted JSON bytes."""
    return json.dumps(query_results, indent=2, default=str).encode("utf-8")


def queries_to_csv(query_results):
    """Convert query answer list to UTF-8 CSV bytes."""
    df = pd.DataFrame(query_results)
    for col in df.columns:
        if df[col].apply(lambda x: isinstance(x, (list, dict))).any():
            df[col] = df[col].apply(lambda x: json.dumps(x) if isinstance(x, (list, dict)) else x)
    return dataframe_to_csv(df)