import streamlit as st
import pandas as pd

from data_loader import (
    load_mandatory_data,
    load_messages,
)

from processor import process_messages
from assistant import IntelligentAssistant

from ui import (
    show_classification,
    show_header,
    show_overview,
    show_sensitive,
    show_tasks,
    show_priorities,
    show_groups,
    show_query_assistant,
)


st.set_page_config(
    page_title="Message Intelligence System",
    page_icon="🔐",
    layout="wide",
)


def main():
    show_header()

    st.sidebar.header("Processing Configuration")

    messages_files = st.sidebar.file_uploader(
        "Upload Messages CSV",
        type=["csv"],
        accept_multiple_files=True,
        help="Upload one or more message CSV datasets.",
    )

    mandatory_files = st.sidebar.file_uploader(
        "Mandatory Message IDs (Optional)",
        type=["csv"],
        accept_multiple_files=True,
        help=(
            "Upload one or more CSVs containing mandatory "
            "message IDs or test datasets. Matching IDs are highlighted "
            "in green throughout all result tables."
        ),
    )

    method = st.sidebar.selectbox(
        "Classification Method",
        [
            "TF-IDF Prototype",
            "Zero-Shot Transformer",
        ],
    )

    if method == "TF-IDF Prototype":
        default_batch = 32
    else:
        default_batch = 8

    batch_size = st.sidebar.selectbox(
        "Batch Size",
        [4, 8, 16, 32],
        index=[4, 8, 16, 32].index(default_batch),
    )

    if not messages_files:
        st.info("Upload one or more message CSV datasets in the sidebar to begin.")

        st.markdown(
            """
### System Workflow

`CSV Dataset(s) → Unique Deduplication & Chronological Sort → Local Sensitive Data Detection & Masking → Classification → Task/Event Extraction → Thread Grouping → Priority Engine → Intelligent Assistant`

- **Privacy & Security**: Sensitive credentials (passwords, OTPs, PINs, bank accounts, auth tokens, addresses) are masked locally before any downstream processing.
- **Classification**: Local TF-IDF prototype matching or zero-shot transformer.
- **Priority & Action Engine**: Multi-signal scoring based on deadline proximity, urgency, sender authority, sensitivity, and chronological updates.
- **Thread Grouping**: Connects multi-message threads across tasks, meetings, and status changes.
- **Intelligent Assistant**: Semantic query engine and question answering with grounded evidence.
"""
        )
        return

    try:
        dataframe = load_messages(messages_files)
    except Exception as error:
        st.error(f"Dataset validation failed: {error}")
        return

    if dataframe.empty:
        st.warning("The uploaded dataset contains no valid message rows.")
        return

    st.success(f"Loaded {len(dataframe)} unique messages (ordered chronologically).")

    # Safe dataset preview displaying message metadata only (no raw text/credentials)
    st.subheader("Dataset Metadata Preview")
    st.caption("Raw message contents are concealed in preview to protect sensitive credentials and PII.")
    preview_columns = ["message_id", "timestamp", "sender"]
    available_columns = [col for col in preview_columns if col in dataframe.columns]

    st.dataframe(
        dataframe[available_columns].head(15),
        use_container_width=True,
        hide_index=True,
    )

    max_messages = len(dataframe)
    message_count = st.sidebar.number_input(
        "Messages to Process",
        min_value=1,
        max_value=max_messages,
        value=max_messages,
        step=1,
    )

    dataframe_to_process = dataframe.head(message_count).copy()

    if st.sidebar.button(
        "Process Dataset",
        type="primary",
        use_container_width=True,
    ):
        progress = st.progress(0)
        status = st.empty()

        def update_progress(processed, total):
            if total > 0:
                progress.progress(min(processed / total, 1.0))
            status.write(f"Processed {processed} / {total} messages...")

        # Load Mandatory IDs and any missing mandatory messages to process
        try:
            mandatory_ids, extra_mandatory_df = load_mandatory_data(
                mandatory_files, existing_df=dataframe_to_process
            )
            if not extra_mandatory_df.empty:
                dataframe_to_process = pd.concat(
                    [dataframe_to_process, extra_mandatory_df], ignore_index=True
                )
                dataframe_to_process = dataframe_to_process.drop_duplicates(
                    subset=["message_id"], keep="last"
                )
                dataframe_to_process = dataframe_to_process.sort_values(
                    "timestamp", kind="stable", na_position="last"
                ).reset_index(drop=True)
        except Exception as error:
            st.error(f"Mandatory Message ID files could not be loaded: {error}")
            return

        try:
            with st.spinner("Processing messages through local intelligence pipeline..."):
                results = process_messages(
                    dataframe_to_process,
                    method,
                    batch_size=batch_size,
                    progress_callback=update_progress,
                )
        except Exception as error:
            st.error("Processing failed.")
            st.exception(error)
            return

        # Initialize Intelligent Assistant with all outcomes
        assistant = IntelligentAssistant(
            classification_df=results.get("classification"),
            tasks_df=results.get("tasks_events"),
            sensitive_df=results.get("sensitive"),
            groups_df=results.get("groups"),
            priorities_df=results.get("priorities"),
            messages_df=dataframe_to_process,
        )

        st.session_state["results"] = results
        st.session_state["mandatory_ids"] = mandatory_ids
        st.session_state["processed_dataframe"] = dataframe_to_process
        st.session_state["assistant"] = assistant

        # Clear any prior query answers for new dataset run
        if "query_answers" in st.session_state:
            del st.session_state["query_answers"]

        progress.progress(1.0)
        status.success(
            f"Processed {len(dataframe_to_process)} messages successfully."
        )
        st.success("Analysis complete. Explore results in the tabs below.")

    if "results" not in st.session_state:
        return

    results = st.session_state["results"]
    mandatory_ids = st.session_state.get("mandatory_ids", set())
    processed_dataframe = st.session_state.get(
        "processed_dataframe", dataframe_to_process
    )
    assistant = st.session_state.get("assistant")

    # If assistant wasn't saved, reconstruct it
    if assistant is None:
        assistant = IntelligentAssistant(
            classification_df=results.get("classification"),
            tasks_df=results.get("tasks_events"),
            sensitive_df=results.get("sensitive"),
            groups_df=results.get("groups"),
            priorities_df=results.get("priorities"),
            messages_df=processed_dataframe,
        )
        st.session_state["assistant"] = assistant

    if mandatory_ids:
        st.caption(
            f"🟢 Highlighted {len(mandatory_ids)} mandatory message IDs throughout all result tables."
        )

    show_overview(processed_dataframe, results)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Message Classification",
            "Tasks & Events",
            "Priority & Action Engine",
            "Related-Message Groups",
            "Sensitive Information",
            "Intelligent Assistant",
        ]
    )

    with tab1:
        show_classification(results, mandatory_ids)

    with tab2:
        show_tasks(results, mandatory_ids)

    with tab3:
        show_priorities(results, mandatory_ids)

    with tab4:
        show_groups(results, mandatory_ids)

    with tab5:
        show_sensitive(results, mandatory_ids)

    with tab6:
        show_query_assistant(assistant, mandatory_ids)


if __name__ == "__main__":
    main()