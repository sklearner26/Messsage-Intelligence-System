import streamlit as st

from results import dataframe_to_csv


def _highlight_message_ids(
    dataframe,
    mandatory_ids,
    id_column="message_id",
):
    """Highlight only mandatory message-ID cells in green."""

    if dataframe.empty:
        return dataframe.style

    if id_column not in dataframe.columns:
        return dataframe.style

    mandatory_ids = {
        str(message_id).strip()
        for message_id in mandatory_ids
    }

    def highlight(row):
        message_id = str(
            row[id_column]
        ).strip()

        if message_id in mandatory_ids:
            return [
                (
                    "background-color: #b7f7c1;"
                    "color: #146c2e;"
                    "font-weight: bold;"
                )
                if column == id_column
                else ""
                for column in row.index
            ]

        return [""] * len(row)

    return dataframe.style.apply(
        highlight,
        axis=1,
    )


def show_header():
    st.title("Message Intelligence System")

    st.caption(
        "Local ML + deterministic privacy protection"
    )


def show_overview(
    dataframe,
    results,
):
    st.subheader("Processing Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Messages",
            len(dataframe),
        )

    with col2:
        st.metric(
            "Classifications",
            len(results["classification"]),
        )

    with col3:
        st.metric(
            "Tasks / Events",
            len(results["tasks_events"]),
        )

    with col4:
        st.metric(
            "Sensitive Detections",
            len(results["sensitive"]),
        )


def show_classification(
    results,
    mandatory_ids,
):
    st.subheader("Message Classification")

    dataframe = results["classification"]

    if dataframe.empty:
        st.info(
            "No classification results."
        )
        return

    display_columns = [
        "message_id",
        "category",
        "confidence_score",
        "reason",
    ]

    available_columns = [
        column
        for column in display_columns
        if column in dataframe.columns
    ]

    display_dataframe = dataframe[
        available_columns
    ]

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_column="message_id",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download Classification Results",
        dataframe_to_csv(dataframe),
        "classification_results.csv",
        "text/csv",
    )


def show_tasks(
    results,
    mandatory_ids,
):
    st.subheader("Tasks & Events")

    dataframe = results["tasks_events"]

    if dataframe.empty:
        st.info(
            "No tasks or events detected."
        )
        return

    st.dataframe(
        _highlight_message_ids(
            dataframe,
            mandatory_ids,
            id_column="source_message_id",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download Tasks & Events",
        dataframe_to_csv(dataframe),
        "task_event_results.csv",
        "text/csv",
    )


def show_sensitive(
    results,
    mandatory_ids,
):
    st.subheader(
        "Sensitive Information"
    )

    dataframe = results["sensitive"]

    if dataframe.empty:
        st.success(
            "No sensitive information detected."
        )
        return

    st.warning(
        "Sensitive values are never displayed."
    )

    st.dataframe(
        _highlight_message_ids(
            dataframe,
            mandatory_ids,
            id_column="message_id",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download Sensitive Results",
        dataframe_to_csv(dataframe),
        "sensitive_information_results.csv",
        "text/csv",
    )