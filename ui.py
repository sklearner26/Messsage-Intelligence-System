import json
import streamlit as st
import pandas as pd

from results import (
    dataframe_to_csv,
    dataframe_to_json,
    queries_to_csv,
    queries_to_json,
)


def _highlight_message_ids(
    dataframe,
    mandatory_ids,
    id_columns=None,
):
    """Highlight only mandatory message-ID cells in green."""
    if dataframe.empty or not mandatory_ids:
        return dataframe.style

    if id_columns is None:
        id_columns = ["message_id", "source_message_id"]
    elif isinstance(id_columns, str):
        id_columns = [id_columns]

    mandatory_ids = {
        str(message_id).strip()
        for message_id in mandatory_ids
        if str(message_id).strip()
    }

    def highlight(row):
        styles = []
        for col in row.index:
            val = row[col]
            is_match = False

            if col in id_columns:
                if str(val).strip() in mandatory_ids:
                    is_match = True
            elif col in ("related_message_ids", "supporting_message_ids"):
                if isinstance(val, (list, tuple, set)):
                    if any(str(item).strip() in mandatory_ids for item in val):
                        is_match = True
                elif isinstance(val, str):
                    if any(mid in val for mid in mandatory_ids):
                        is_match = True

            if is_match:
                styles.append(
                    "background-color: #b7f7c1; color: #146c2e; font-weight: bold;"
                )
            else:
                styles.append("")
        return styles

    return dataframe.style.apply(highlight, axis=1)


def show_header():
    st.title("Message Intelligence System")
    st.caption("Local Intelligence Engine • Deterministic Privacy & Masking • Thread Grouping & Priority Engine")


def show_overview(
    dataframe,
    results,
):
    st.subheader("System Processing Overview")

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric("Messages", len(dataframe))

    with col2:
        st.metric("Classifications", len(results.get("classification", [])))

    with col3:
        st.metric("Tasks / Events", len(results.get("tasks_events", [])))

    with col4:
        st.metric("Action Priorities", len(results.get("priorities", [])))

    with col5:
        st.metric("Message Groups", len(results.get("groups", [])))

    with col6:
        st.metric("Sensitive Detections", len(results.get("sensitive", [])))


def show_classification(
    results,
    mandatory_ids,
):
    st.subheader("Message Classification")
    dataframe = results.get("classification", pd.DataFrame())

    if dataframe.empty:
        st.info("No classification results.")
        return

    display_columns = [
        "message_id",
        "category",
        "confidence_score",
        "reason",
        "masked_message",
    ]

    available_columns = [
        col for col in display_columns if col in dataframe.columns
    ]

    display_dataframe = dataframe[available_columns]

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_columns=["message_id"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Classification (CSV)",
            dataframe_to_csv(dataframe),
            "classification_results.csv",
            "text/csv",
            key="dl_class_csv",
        )
    with col2:
        st.download_button(
            "Download Classification (JSON)",
            dataframe_to_json(dataframe),
            "classification_results.json",
            "application/json",
            key="dl_class_json",
        )


def show_tasks(
    results,
    mandatory_ids,
):
    st.subheader("Tasks & Events Extraction")
    dataframe = results.get("tasks_events", pd.DataFrame())

    if dataframe.empty:
        st.info("No tasks or events detected.")
        return

    display_columns = [
        "item_id",
        "type",
        "title",
        "date_or_deadline",
        "time",
        "person",
        "priority",
        "source_message_id",
        "extraction_reason",
    ]

    available_columns = [
        col for col in display_columns if col in dataframe.columns
    ]

    display_dataframe = dataframe[available_columns]

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_columns=["source_message_id"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Tasks & Events (CSV)",
            dataframe_to_csv(dataframe),
            "task_event_results.csv",
            "text/csv",
            key="dl_tasks_csv",
        )
    with col2:
        st.download_button(
            "Download Tasks & Events (JSON)",
            dataframe_to_json(dataframe),
            "task_event_results.json",
            "application/json",
            key="dl_tasks_json",
        )


def show_priorities(
    results,
    mandatory_ids,
):
    st.subheader("Priority & Action Engine")
    dataframe = results.get("priorities", pd.DataFrame())

    if dataframe.empty:
        st.info("No priority evaluations available.")
        return

    st.caption(
        "Actionable items evaluated dynamically using deadline proximity, urgency signals, "
        "sender authority, linked sensitivity, and chronological updates."
    )

    display_columns = [
        "message_id",
        "item_id",
        "priority",
        "confidence",
        "signals",
        "reason",
    ]

    available_columns = [
        col for col in display_columns if col in dataframe.columns
    ]

    display_dataframe = dataframe[available_columns].copy()
    if "signals" in display_dataframe.columns:
        display_dataframe["signals"] = display_dataframe["signals"].apply(
            lambda s: ", ".join(s) if isinstance(s, list) else str(s)
        )

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_columns=["message_id"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Priorities (CSV)",
            dataframe_to_csv(dataframe),
            "priority_action_results.csv",
            "text/csv",
            key="dl_prio_csv",
        )
    with col2:
        st.download_button(
            "Download Priorities (JSON)",
            dataframe_to_json(dataframe),
            "priority_action_results.json",
            "application/json",
            key="dl_prio_json",
        )


def show_groups(
    results,
    mandatory_ids,
):
    st.subheader("Related-Message Groups")
    dataframe = results.get("groups", pd.DataFrame())

    if dataframe.empty:
        st.info("No message groups formed.")
        return

    st.caption(
        "Messages linked by underlying subject, topic, and chronological status evolution."
    )

    display_columns = [
        "group_id",
        "title",
        "status",
        "latest_deadline",
        "confidence",
        "related_message_ids",
        "summary",
    ]

    available_columns = [
        col for col in display_columns if col in dataframe.columns
    ]

    display_dataframe = dataframe[available_columns].copy()
    if "related_message_ids" in display_dataframe.columns:
        display_dataframe["related_message_ids"] = display_dataframe[
            "related_message_ids"
        ].apply(lambda ids: ", ".join(ids) if isinstance(ids, list) else str(ids))

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_columns=["related_message_ids"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Groups (CSV)",
            dataframe_to_csv(dataframe),
            "related_message_groups.csv",
            "text/csv",
            key="dl_groups_csv",
        )
    with col2:
        st.download_button(
            "Download Groups (JSON)",
            dataframe_to_json(dataframe),
            "related_message_groups.json",
            "application/json",
            key="dl_groups_json",
        )


def show_sensitive(
    results,
    mandatory_ids,
):
    st.subheader("Sensitive Information & Privacy Protection")
    dataframe = results.get("sensitive", pd.DataFrame())

    if dataframe.empty:
        st.success("No sensitive information detected.")
        return

    st.warning(
        "Sensitive values are masked deterministically. Raw credentials and PII are never displayed or stored."
    )

    display_columns = [
        "message_id",
        "sensitivity_type",
        "risk",
        "recommended_action",
        "detection_reason",
        "masked_text",
    ]

    available_columns = [
        col for col in display_columns if col in dataframe.columns
    ]

    display_dataframe = dataframe[available_columns]

    st.dataframe(
        _highlight_message_ids(
            display_dataframe,
            mandatory_ids,
            id_columns=["message_id"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Sensitive Detections (CSV)",
            dataframe_to_csv(dataframe),
            "sensitive_information_results.csv",
            "text/csv",
            key="dl_sens_csv",
        )
    with col2:
        st.download_button(
            "Download Sensitive Detections (JSON)",
            dataframe_to_json(dataframe),
            "sensitive_information_results.json",
            "application/json",
            key="dl_sens_json",
        )


def show_query_assistant(
    assistant,
    mandatory_ids,
):
    st.subheader("Intelligent Assistant & Semantic Query Engine")
    st.markdown(
        "Ask questions across the processed messages, tasks, priorities, groups, and sensitive data. "
        "Upload a query file or paste your queries below."
    )

    tab_input1, tab_input2 = st.tabs(["Upload Query File", "Paste Query Text"])

    uploaded_query_file = None
    pasted_query_text = ""

    with tab_input1:
        uploaded_query_file = st.file_uploader(
            "Upload Query Dataset (CSV, JSON, or TXT)",
            type=["csv", "json", "txt", "tsv"],
            key="query_file_uploader",
        )

    with tab_input2:
        pasted_query_text = st.text_area(
            "Paste Query / Queries (One per line or JSON/CSV format)",
            placeholder="What tasks should I complete today?\nWhich critical tasks are pending?\nWas the compliance form approved by the finance director?",
            height=120,
            key="query_text_area",
        )

    run_queries = st.button("Execute Queries", type="primary", use_container_width=True)

    if run_queries:
        queries_to_run = []
        from data_loader import load_queries

        if uploaded_query_file is not None:
            queries_to_run = load_queries(uploaded_query_file)
        elif pasted_query_text.strip():
            queries_to_run = load_queries(pasted_query_text)

        if not queries_to_run:
            st.warning("Please upload a query file or enter query text.")
            return

        with st.spinner("Processing queries using semantic index and rule reasoning..."):
            query_answers = assistant.batch_answer(queries_to_run)
            st.session_state["query_answers"] = query_answers

    if "query_answers" in st.session_state:
        answers = st.session_state["query_answers"]

        st.success(f"Generated answers for {len(answers)} queries.")

        # Render each answer as an interactive card
        for idx, ans in enumerate(answers):
            qid = ans.get("query_id", f"Q{idx+1:02d}")
            qtext = ans.get("query", "")
            ans_text = ans.get("answer", "")
            mids = ans.get("supporting_message_ids", [])
            gid = ans.get("group_id")
            reason = ans.get("reason", "")
            scores = ans.get("relevance_scores", {})

            with st.expander(f"**[{qid}] {qtext}**", expanded=(idx < 3)):
                st.markdown(f"**Answer:**\n{ans_text}")

                col_a, col_b = st.columns([1, 1])
                with col_a:
                    if mids:
                        # Highlight mandatory IDs
                        rendered_mids = []
                        for m in mids:
                            if m in mandatory_ids:
                                rendered_mids.append(f"`🟢 {m}`")
                            else:
                                rendered_mids.append(f"`{m}`")
                        st.markdown(f"**Supporting Messages:** {', '.join(rendered_mids)}")
                    if gid:
                        st.markdown(f"**Related Group:** `{gid}`")
                with col_b:
                    if reason:
                        st.markdown(f"**Selection Reason:** {reason}")
                    if scores:
                        score_items = [f"{k}: {v}" for k, v in list(scores.items())[:4]]
                        st.markdown(f"**Relevance Scores:** {', '.join(score_items)}")

                # JSON View of the exact specification output
                with st.expander("Structured JSON Output", expanded=False):
                    st.json(ans)

        # Download Buttons for query answers
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Query Answers (JSON)",
                queries_to_json(answers),
                "query_answers.json",
                "application/json",
                key="dl_answers_json",
            )
        with col2:
            st.download_button(
                "Download Query Answers (CSV)",
                queries_to_csv(answers),
                "query_answers.csv",
                "text/csv",
                key="dl_answers_csv",
            )