
import streamlit as st
import requests
import pandas as pd

BASE_API = "http://127.0.0.1:8000"

HISTORY_API = f"{BASE_API}/investigations"


st.set_page_config(
    page_title="Investigation History",
    page_icon="📁",
    layout="wide"
)

st.title("📁 Investigation History")

st.caption(
    "Review historical AML investigations, "
    "inspect AI reports and manage investigator decisions."
)

st.divider()


# --------------------------------------------------
# 1. Retrieve all investigations
# --------------------------------------------------

st.subheader("All Investigations")

try:

    response = requests.get(
        HISTORY_API,
        params={"limit": 100, "offset": 0},
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    investigations = result["investigations"]

    if not investigations:

        st.info("No investigations found. Run an investigation first.")

        st.stop()

    history_df = pd.DataFrame(investigations)

    # Summary metrics
    total = result["total"]

    pending = sum(
        item["review_status"] == "Pending"
        for item in investigations
    )

    escalated = sum(
        item["review_status"] == "Escalated"
        for item in investigations
    )

    approved = sum(
        item["review_status"] == "Approved"
        for item in investigations
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Investigations", total)
    col2.metric("Pending Reviews", pending)
    col3.metric("Approved", approved)
    col4.metric("Escalated", escalated)

    st.divider()

    # --------------------------------------------------
    # 2. Search and filter investigations
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        search_query = st.text_input(
            "Search Transaction ID",
            placeholder="Enter transaction ID..."
        )

    with col2:

        status_filter = st.selectbox(
            "Filter by Review Status",
            [
                "All",
                "Pending",
                "Approved",
                "Escalated"
            ]
        )

    filtered_df = history_df.copy()

    if search_query:

        filtered_df = filtered_df[
            filtered_df["transaction_id"]
            .str.contains(
                search_query,
                case=False,
                na=False
            )
        ]

    if status_filter != "All":

        filtered_df = filtered_df[
            filtered_df["review_status"] == status_filter
        ]

    st.caption(
        f"Showing {len(filtered_df)} of {total} investigations"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # 3. Select an investigation
    # --------------------------------------------------

    st.subheader("Open Investigation")

    transaction_ids = filtered_df["transaction_id"].tolist()

    if not transaction_ids:

        st.warning("No investigations match your filters.")
        st.stop()

    selected_id = st.selectbox(
        "Select Transaction ID",
        transaction_ids
    )

    if st.button(
        "Load Investigation",
        type="primary"
    ):

        st.session_state["history_selected_id"] = selected_id

    # --------------------------------------------------
    # 4. Display complete investigation
    # --------------------------------------------------

    if "history_selected_id" in st.session_state:

        transaction_id = st.session_state["history_selected_id"]

        if transaction_id not in transaction_ids:

            st.warning(
                "The selected investigation is no longer in the filtered results."
            )
            st.stop()

        detail_response = requests.get(
            f"{HISTORY_API}/{transaction_id}",
            timeout=30
        )

        detail_response.raise_for_status()

        investigation = detail_response.json()

        st.divider()

        st.header(f"Case: {transaction_id}")

        col1, col2, col3 = st.columns([1, 1.5, 1])

        col1.metric(
            "Risk Score",
            f"{investigation['risk_score']:.4f}"
        )

        col2.metric(
            "Prediction",
            investigation["risk_prediction"].replace(
                "_", " "
            ).title()
        )

        col3.metric(
            "Review Status",
            investigation["review_status"]
        )

        # Transaction details
        with st.expander("Original Transaction Data"):

            st.json(investigation["transaction_data"])

        # Investigation summary
        st.subheader("Investigation Summary")

        st.write(investigation["investigation_summary"])

        # AI report
        st.subheader("AI Investigation Report")

        report = investigation.get("investigation_report") or {}

        if isinstance(report, dict):

            for section, content in report.items():

                if section == "sources":
                    continue

                with st.expander(
                    section.replace("_", " ").title()
                ):

                    if isinstance(content, list):

                        for item in content:
                            st.markdown(f"- {item}")

                    else:
                        st.write(content)

        else:
            st.warning("No structured investigation report available.")

        # Regulatory evidence
        st.subheader("Retrieved Regulatory Evidence")

        documents = investigation.get("retrieved_documents") or []

        if documents:

            for index, document in enumerate(documents, 1):

                with st.expander(f"Evidence {index}"):

                    st.write(
                        f"**Source:** {document.get('source', 'Unknown')}"
                    )

                    st.write(
                        f"**Page:** {document.get('page_number', 'Unknown')}"
                    )

                    st.write(
                        document.get("text", "No text available.")
                    )

        else:
            st.info("No retrieved documents available.")

        st.divider()

        # --------------------------------------------------
        # 5. Human review
        # --------------------------------------------------

        st.subheader("Investigator Review")

        st.write(
            f"Current status: **{investigation['review_status']}**"
        )

        current_status = investigation["review_status"]

        status_options = [
            "Pending",
            "Approved",
            "Escalated"
        ]

        selected_status = st.selectbox(
            "Update Review Status",
            status_options,
            index=status_options.index(current_status),
            key=f"review_status_{transaction_id}"
        )

        review_notes = st.text_area(
            "Investigator Notes",
            value=investigation.get("review_notes") or "",
            placeholder="Enter your investigation findings...",
            height=130,
            key=f"review_notes_{transaction_id}"
        )

        if st.button(
            "Save Review Decision",
            type="primary",
            use_container_width=True
        ):

            try:

                review_payload = {
                    "review_status": selected_status,
                    "review_notes": review_notes
                }

                update_response = requests.patch(
                    f"{HISTORY_API}/{transaction_id}/review",
                    json=review_payload,
                    timeout=30
                )

                update_response.raise_for_status()

                st.success(
                    "Investigator review saved successfully!"
                )

                st.rerun()

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Could not save review: {error}"
                )


except requests.exceptions.RequestException as error:

    st.error(f"Backend connection failed: {error}")

except (KeyError, ValueError) as error:

    st.error(f"Could not process investigation data: {error}")
