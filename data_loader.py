import io
import json
import re
import pandas as pd

from config import (
    REQUIRED_COLUMNS,
    COLUMN_ALIASES,
    QUERY_ID_ALIASES,
    QUERY_TEXT_ALIASES,
)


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


def _load_single_message_file(uploaded_file):
    dataframe = pd.read_csv(uploaded_file)
    dataframe = normalise_columns(dataframe)
    validate_dataset(dataframe)
    return dataframe


def load_messages(uploaded_files):
    """
    Load one or more message dataset CSV files.
    De-duplicates messages uniquely by message_id and sorts them chronologically.
    """
    if not uploaded_files:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    if not isinstance(uploaded_files, (list, tuple)):
        uploaded_files = [uploaded_files]

    dfs = []
    for file_obj in uploaded_files:
        if file_obj is not None:
            df = _load_single_message_file(file_obj)
            dfs.append(df)

    if not dfs:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    combined = pd.concat(dfs, ignore_index=True)

    combined["message_id"] = (
        combined["message_id"]
        .astype(str)
        .str.strip()
    )

    # De-duplicate uniquely by message_id, keeping the latest occurrence
    combined = combined.drop_duplicates(subset=["message_id"], keep="last")

    combined["timestamp"] = pd.to_datetime(
        combined["timestamp"],
        errors="coerce",
    )

    combined["message"] = (
        combined["message"]
        .fillna("")
        .astype(str)
    )

    combined["sender"] = (
        combined["sender"]
        .fillna("")
        .astype(str)
    )

    combined["_original_order"] = range(len(combined))

    combined = combined.sort_values(
        ["timestamp", "_original_order"],
        kind="stable",
        na_position="last",
    )

    combined = combined.drop(columns=["_original_order"])
    combined = combined.reset_index(drop=True)

    return combined


def load_mandatory_data(uploaded_files, existing_df=None):
    """
    Load one or more mandatory files.
    Returns:
    - mandatory_ids: set of string message IDs
    - additional_messages_df: DataFrame of missing mandatory message rows to append if any
    """
    if not uploaded_files:
        return set(), pd.DataFrame(columns=REQUIRED_COLUMNS)

    if not isinstance(uploaded_files, (list, tuple)):
        uploaded_files = [uploaded_files]

    mandatory_ids = set()
    extra_dfs = []
    existing_ids = set(existing_df["message_id"].astype(str).str.strip()) if existing_df is not None and not existing_df.empty else set()

    for file_obj in uploaded_files:
        if file_obj is None:
            continue

        try:
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            dataframe = pd.read_csv(file_obj)
            if dataframe.empty:
                continue

            # Check if this is a full message dataset
            norm_df = normalise_columns(dataframe.copy())
            has_all_cols = all(col in norm_df.columns for col in REQUIRED_COLUMNS)

            if has_all_cols:
                norm_df["message_id"] = norm_df["message_id"].astype(str).str.strip()
                norm_df["timestamp"] = pd.to_datetime(norm_df["timestamp"], errors="coerce")
                norm_df["message"] = norm_df["message"].fillna("").astype(str)
                norm_df["sender"] = norm_df["sender"].fillna("").astype(str)

                # Add all IDs to mandatory_ids
                for mid in norm_df["message_id"]:
                    if mid:
                        mandatory_ids.add(mid)

                # Check if there are messages not present in existing_ids
                missing_mask = ~norm_df["message_id"].isin(existing_ids)
                missing_rows = norm_df[missing_mask]
                if not missing_rows.empty:
                    extra_dfs.append(missing_rows)
            else:
                # Extract ID column only
                columns = {
                    _normalise_column(column): column
                    for column in dataframe.columns
                }

                selected = None
                for alias in ["message id", "message_id", "id", "msg id", "msg_id"]:
                    if alias in columns:
                        selected = columns[alias]
                        break

                if selected is None:
                    selected = dataframe.columns[0]

                ids = (
                    dataframe[selected]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .tolist()
                )

                for mid in ids:
                    if mid:
                        mandatory_ids.add(mid)

        except Exception:
            pass

    if extra_dfs:
        combined_extras = pd.concat(extra_dfs, ignore_index=True)
        combined_extras = combined_extras.drop_duplicates(subset=["message_id"], keep="last")
    else:
        combined_extras = pd.DataFrame(columns=REQUIRED_COLUMNS)

    return mandatory_ids, combined_extras


def load_mandatory_ids(uploaded_files):
    """Legacy helper returning just the set of mandatory IDs."""
    ids, _ = load_mandatory_data(uploaded_files)
    return ids


def load_queries(source):
    """
    Parse queries from either:
    1. An uploaded file (CSV, JSON, or TXT)
    2. A raw pasted string
    Returns a list of dicts: [{'query_id': '...', 'query': '...'}, ...]
    """
    if source is None:
        return []

    # If it's already a string
    if isinstance(source, str):
        content = source.strip()
        if not content:
            return []

        # Try parsing as JSON first
        if (content.startswith("[") and content.endswith("]")) or (
            content.startswith("{") and content.endswith("}")
        ):
            try:
                data = json.loads(content)
                parsed = _parse_json_queries(data)
                if parsed:
                    return parsed
            except Exception:
                pass

        # Try parsing as CSV/TSV
        if "\n" in content or "," in content:
            try:
                df = pd.read_csv(io.StringIO(content))
                parsed = _parse_df_queries(df)
                if parsed:
                    return parsed
            except Exception:
                pass

        # Fallback: line-by-line text parsing
        return _parse_lines_queries(content.splitlines())

    # If it's a file-like object
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
        parsed = _parse_df_queries(df)
        if parsed:
            return parsed
    except Exception:
        pass

    try:
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
        if isinstance(raw, bytes):
            raw_text = raw.decode("utf-8", errors="replace")
        else:
            raw_text = str(raw)
        return load_queries(raw_text)
    except Exception:
        return []


def _parse_df_queries(df):
    if df.empty:
        return []

    queries = []
    columns_norm = {_normalise_column(col): col for col in df.columns}

    query_col = None
    for alias in QUERY_TEXT_ALIASES:
        norm = _normalise_column(alias)
        if norm in columns_norm:
            query_col = columns_norm[norm]
            break

    if query_col is None:
        query_col = df.columns[-1]

    id_col = None
    for alias in QUERY_ID_ALIASES:
        norm = _normalise_column(alias)
        if norm in columns_norm:
            id_col = columns_norm[norm]
            break

    for idx, row in df.iterrows():
        q_text = str(row[query_col]).strip() if pd.notna(row[query_col]) else ""
        if not q_text or q_text.lower() == "nan":
            continue

        if id_col and pd.notna(row[id_col]):
            qid = str(row[id_col]).strip()
        else:
            qid = f"Q{idx + 1:02d}"

        queries.append({"query_id": qid, "query": q_text})

    return queries


def _parse_json_queries(data):
    queries = []
    if isinstance(data, dict):
        if "queries" in data and isinstance(data["queries"], list):
            data = data["queries"]
        else:
            for k, v in data.items():
                if isinstance(v, str):
                    queries.append({"query_id": str(k), "query": v.strip()})
                elif isinstance(v, dict) and "query" in v:
                    queries.append(
                        {"query_id": str(k), "query": str(v["query"]).strip()}
                    )
            return queries

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if isinstance(item, str):
                queries.append({"query_id": f"Q{idx + 1:02d}", "query": item.strip()})
            elif isinstance(item, dict):
                qid = item.get("query_id") or item.get("id") or f"Q{idx + 1:02d}"
                qtext = item.get("query") or item.get("question") or item.get("text") or ""
                if qtext:
                    queries.append({"query_id": str(qid).strip(), "query": str(qtext).strip()})

    return queries


def _parse_lines_queries(lines):
    queries = []
    idx = 1
    for line in lines:
        line = line.strip()
        if not line:
            continue

        match = re.match(r"^([A-Za-z0-9_-]{1,10})[:,\t ]\s*(.+)$", line)
        if match and match.group(1).upper().startswith(("Q", "DQ", "QUERY")):
            qid = match.group(1).strip()
            qtext = match.group(2).strip()
        else:
            qid = f"Q{idx:02d}"
            qtext = line
            idx += 1

        queries.append({"query_id": qid, "query": qtext})

    return queries