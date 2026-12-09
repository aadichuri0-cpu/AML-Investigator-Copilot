
import streamlit as st
import requests
import pandas as pd

EVALUATION_API = "http://127.0.0.1:8000/evaluation/run"

st.set_page_config(
    page_title="Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Evaluation Dashboard")

st.write(
    "Evaluate the performance of the AML Investigator Copilot's "
    "Retrieval-Augmented Generation (RAG) system."
)

st.divider()

# Run evaluation
if st.button("Run Evaluation", type="primary"):

    with st.spinner("Running RAG evaluation... This may take a moment."):

        try:
            response = requests.post(
                EVALUATION_API,
                timeout=300
            )

            response.raise_for_status()

            result = response.json()["results"]

            st.session_state["evaluation_results"] = result

            st.success("Evaluation completed successfully!")

        except requests.exceptions.RequestException as error:
            st.error(f"Could not run evaluation: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected evaluation response: {error}")


# Display results
if "evaluation_results" in st.session_state:

    results = st.session_state["evaluation_results"]

    summary = results["summary"]

    st.subheader("Overall Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Recall@5",
        f"{summary['average_recall_at_5']:.2%}"
    )

    col2.metric(
        "Average Faithfulness",
        f"{summary['average_faithfulness']:.2%}"
    )

    col3.metric(
        "Answer Relevance",
        f"{summary['average_answer_relevance']:.2%}"
    )

    st.divider()

    # Retrieval evaluation
    st.subheader("1. Retrieval Evaluation")

    st.caption(
        f"Questions evaluated: {summary['retrieval_questions']}"
    )

    retrieval_df = pd.DataFrame(
        results["retrieval_results"]
    )

    if not retrieval_df.empty:
        st.dataframe(
            retrieval_df,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # Answer evaluation
    st.subheader("2. Answer Quality Evaluation")

    st.caption(
        f"Questions evaluated: {summary['answer_questions']}"
    )

    answer_df = pd.DataFrame(
        results["answer_results"]
    )

    if not answer_df.empty:

        display_columns = [
            column for column in [
                "question",
                "faithfulness",
                "answer_relevance",
                "reason"
            ]
            if column in answer_df.columns
        ]

        st.dataframe(
            answer_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        # Individual answer inspection
        st.subheader("Inspect Generated Answers")

        for index, row in answer_df.iterrows():

            with st.expander(
                f"Question {index + 1}: {row.get('question', 'Question')}"
            ):

                st.markdown("**Generated Answer**")

                st.write(
                    row.get("generated_answer", "Not available")
                )

                st.markdown("**Evaluation Reason**")

                st.write(
                    row.get("reason", "Not available")
                )

                st.write(
                    "Faithfulness:",
                    row.get("faithfulness", "N/A")
                )

                st.write(
                    "Answer Relevance:",
                    row.get("answer_relevance", "N/A")
                )

else:
    st.info(
        "Click 'Run Evaluation' to evaluate the RAG system "
        "and view its performance."
    )
