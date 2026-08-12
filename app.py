import streamlit as st

from data_loader import (
    load_mandatory_ids,
    load_messages,
)

from processor import process_messages

from ui import (
    show_classification,
    show_header,
    show_overview,
    show_sensitive,
    show_tasks,
)


st.set_page_config(
    page_title="Message Intelligence",
    page_icon="🔐",
    layout="wide",
)


def main():

    show_header()

    st.sidebar.header(
        "Processing Configuration"
    )

    messages_file = st.sidebar.file_uploader(
        "Upload Messages CSV",
        type=["csv"],
        help="Upload the main message dataset.",
    )

    mandatory_file = st.sidebar.file_uploader(
        "Mandatory Message IDs (Optional)",
        type=["csv"],
        help=(
            "Optional CSV containing the mandatory "
            "message IDs. Matching IDs are highlighted "
            "in green throughout the results."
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
        index=[4, 8, 16, 32].index(
            default_batch
        ),
    )

    if messages_file is None:

        st.info(
            "Upload your message CSV dataset "
            "to begin."
        )

        st.markdown(
            """
### Processing Flow

`CSV → Chronological Sort → Local PII Detection → Masking → Classification → Task/Event Extraction → Results`

The application does **not** use an LLM or external AI API.

Classification uses either:

- TF-IDF prototype matching
- Local zero-shot transformer

Sensitive information detection uses deterministic local regex rules.

The optional Mandatory Message ID file is used only to
highlight matching message IDs in the result tables.
"""
        )

        return

    try:

        dataframe = load_messages(
            messages_file
        )

    except Exception as error:

        st.error(
            f"Dataset validation failed: {error}"
        )

        return

    st.success(
        f"Loaded {len(dataframe)} messages."
    )

    st.caption(
        "Messages are processed in chronological order."
    )

    st.subheader(
        "Dataset Structure"
    )

    preview_columns = [
        "message_id",
        "timestamp",
        "sender",
    ]

    available_columns = [
        column
        for column in preview_columns
        if column in dataframe.columns
    ]

    st.dataframe(
        dataframe[
            available_columns
        ].head(20),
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

    dataframe_to_process = (
        dataframe
        .head(message_count)
        .copy()
    )
    if st.sidebar.button(
        "Process Dataset",
        type="primary",
        use_container_width=True,
    ):

        progress = st.progress(0)

        status = st.empty()

        def update_progress(
            processed,
            total,
        ):

            if total > 0:

                progress.progress(
                    min(
                        processed / total,
                        1.0,
                    )
                )

            status.write(
                f"Processed {processed} / {total}"
            )

        try:

            if mandatory_file is not None:

                mandatory_ids = load_mandatory_ids(
                    mandatory_file
                )

                mandatory_ids = {
                    str(message_id).strip()
                    for message_id in mandatory_ids
                    if str(message_id).strip()
                }

            else:

                mandatory_ids = set()

        except Exception as error:

            st.error(
                "Mandatory Message ID file "
                f"could not be loaded: {error}"
            )

            return

        try:

            with st.spinner(
                "Processing messages..."
            ):

                results = process_messages(
                    dataframe_to_process,
                    method,
                    batch_size=batch_size,
                    progress_callback=(
                        update_progress
                    ),
                )

        except Exception as error:

            st.error(
                "Processing failed."
            )

            st.exception(error)

            return

        st.session_state[
            "results"
        ] = results

        st.session_state[
            "mandatory_ids"
        ] = mandatory_ids

        st.session_state[
            "processed_dataframe"
        ] = dataframe_to_process

        progress.progress(1.0)

        status.success(
            f"Processed "
            f"{len(dataframe_to_process)} "
            "messages successfully."
        )

        st.success(
            "Processing completed."
        )

    if "results" not in st.session_state:

        return
    results = st.session_state[
        "results"
    ]

    mandatory_ids = st.session_state.get(
        "mandatory_ids",
        set(),
    )

    processed_dataframe = (
        st.session_state.get(
            "processed_dataframe",
            dataframe_to_process,
        )
    )

    if mandatory_ids:

        st.caption(
            "🟢 Green Message IDs indicate "
            "mandatory IDs from the optional "
            "reference dataset."
        )

    show_overview(
        processed_dataframe,
        results,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Classification",
            "Tasks & Events",
            "Sensitive Information",
        ]
    )

    with tab1:

        show_classification(
            results,
            mandatory_ids,
        )

    with tab2:

        show_tasks(
            results,
            mandatory_ids,
        )

    with tab3:

        show_sensitive(
            results,
            mandatory_ids,
        )


if __name__ == "__main__":
    main()