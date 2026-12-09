
import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Transaction Explorer",
    page_icon="📊",
    layout="wide"
)

PREDICTION_API = "http://127.0.0.1:8000/predict/csv"
INVESTIGATION_API = "http://127.0.0.1:8000/investigate"

st.title("📊 Transaction Explorer")
st.caption("Upload, analyse and investigate AML transactions.")

st.divider()

# 1. Upload dataset
st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")

        col1, col2 = st.columns(2)
        col1.metric("Total Records", len(df))
        col2.metric("Total Columns", len(df.columns))

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # 2. Run ML predictions
        if st.button("Analyse Transactions", type="primary"):

            try:
                with st.spinner("Running ML predictions..."):

                    response = requests.post(
                        PREDICTION_API,
                        files={
                            "file": (
                                uploaded_file.name,
                                uploaded_file.getvalue(),
                                "text/csv"
                            )
                        },
                        timeout=180
                    )

                    response.raise_for_status()
                    result = response.json()

                results_df = pd.DataFrame(result["results"])

                if len(df) != len(results_df):
                    st.error("Original data and prediction counts do not match.")
                    st.stop()

                # Combine original data and model predictions
                display_df = pd.concat(
                    [
                        df.reset_index(drop=True),
                        results_df.reset_index(drop=True)
                    ],
                    axis=1
                )

                st.session_state["display_df"] = display_df
                st.session_state["original_df"] = df

                st.success("Transaction analysis completed!")

            except requests.exceptions.RequestException as error:
                st.error(f"Backend request failed: {error}")

            except (ValueError, KeyError) as error:
                st.error(f"Could not process predictions: {error}")

        # 3. Display results after prediction
        if "display_df" in st.session_state:

            display_df = st.session_state["display_df"]
            df = st.session_state["original_df"]

            suspicious_only = display_df[
                display_df["prediction"] == "suspicious"
            ]

            st.divider()
            st.subheader("Analysis Results")

            total = len(display_df)
            suspicious_count = len(suspicious_only)

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", total)
            col2.metric("Suspicious Transactions", suspicious_count)

            suspicious_rate = (
                suspicious_count / total * 100 if total else 0
            )

            col3.metric(
                "Suspicious Rate",
                f"{suspicious_rate:.2f}%"
            )

            st.subheader("Transaction Risk Results")

            st.dataframe(
                display_df,
                use_container_width=True
            )

            with st.expander("View Suspicious Transactions"):
                st.dataframe(
                    suspicious_only,
                    use_container_width=True
                )


            # 4. Search, filter and select a transaction
            st.divider()
            st.subheader("Investigate a Transaction")

            search_query = st.text_input(
                "Search transactions",
                placeholder="Search bank, country, payment format..."
            )

            suspicious_filter = st.checkbox(
                "Show suspicious transactions only"
            )

            filtered_df = display_df.copy()

            # Filter suspicious transactions
            if suspicious_filter:
                filtered_df = filtered_df[
                    filtered_df["prediction"] == "suspicious"
                ]

            # Search across relevant columns
            searchable_columns = [
                column for column in [
                    "record_key",
                    "from_bank",
                    "to_bank",
                    "from_country",
                    "to_country",
                    "payment_format",
                    "prediction"
                ]
                if column in filtered_df.columns
            ]

            if search_query:
                search_mask = (
                    filtered_df[searchable_columns]
                    .astype(str)
                    .apply(
                        lambda column: column.str.contains(
                            search_query,
                            case=False,
                            na=False
                        )
                    )
                    .any(axis=1)
                )

                filtered_df = filtered_df[search_mask]

            st.caption(
                f"Showing {len(filtered_df):,} of "
                f"{len(display_df):,} transactions"
            )

            # Interactive table
            selection_event = st.dataframe(
                filtered_df,
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="transaction_table"
            )

            selected_rows = selection_event.selection.rows

            # Investigate the selected transaction
            if selected_rows:

                selected_index = filtered_df.index[selected_rows[0]]
                selected_transaction = df.loc[selected_index]

                st.divider()
                st.subheader("Selected Transaction Details")

                st.json(selected_transaction.to_dict())

                if st.button(
                    "Investigate Selected Transaction",
                    type="primary",
                    use_container_width=True
                ):

                    required_fields = [
                        "timestamp",
                        "from_bank",
                        "from_country",
                        "to_bank",
                        "to_country",
                        "receiving_currency",
                        "payment_currency",
                        "payment_format",
                        "amount_received",
                        "amount_paid"
                    ]

                    missing_fields = [
                        field for field in required_fields
                        if field not in selected_transaction.index
                        or pd.isna(selected_transaction[field])
                    ]

                    if missing_fields:
                        st.error(
                            f"Missing transaction fields: {missing_fields}"
                        )

                    else:
                        transaction_payload = {
                            "timestamp": str(selected_transaction["timestamp"]),
                            "from_bank": str(selected_transaction["from_bank"]),
                            "from_country": str(selected_transaction["from_country"]),
                            "to_bank": str(selected_transaction["to_bank"]),
                            "to_country": str(selected_transaction["to_country"]),
                            "receiving_currency": str(selected_transaction["receiving_currency"]),
                            "payment_currency": str(selected_transaction["payment_currency"]),
                            "payment_format": str(selected_transaction["payment_format"]),
                            "amount_received": float(selected_transaction["amount_received"]),
                            "amount_paid": float(selected_transaction["amount_paid"])
                        }

                        try:
                            with st.spinner(
                                "Generating investigation report..."
                            ):

                                response = requests.post(
                                    INVESTIGATION_API,
                                    json=transaction_payload,
                                    timeout=180
                                )

                                response.raise_for_status()
                                investigation = response.json()

                            st.session_state["investigation_result"] = investigation

                            st.success("Investigation completed!")

                        except requests.exceptions.RequestException as error:
                            st.error(f"Investigation failed: {error}")

            # 5. Display investigation report
            if "investigation_result" in st.session_state:

                investigation = st.session_state["investigation_result"]

                st.divider()
                st.subheader("Investigation Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Risk Score",
                    f"{investigation['risk_score']:.4f}"
                )

                col2.metric(
                    "Prediction",
                    investigation["risk_prediction"].replace("_", " ").title()
                )

                col3.metric(
                    "Threshold",
                    investigation["risk_threshold"]
                )

                st.subheader("Investigation Summary")
                st.write(investigation["investigation_summary"])

                st.subheader("Structured Investigation Report")

                report = investigation["investigation_report"]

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

                st.subheader("Regulatory Evidence")

                for source in report.get("sources", []):

                    st.markdown(
                        f"**{source['source']} — Page {source['page_number']}**"
                    )
                    st.caption(f"Source ID: {source['source_id']}")

    except (ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not read CSV file: {error}")
