# AML Investigator Copilot

**An AI-powered financial crime investigation assistant combining Machine Learning, Hybrid RAG, and Multi-Agent Orchestration.**

AML Investigator Copilot is an intelligent investigation platform designed to assist financial crime investigators in analysing suspicious transactions, retrieving relevant regulatory guidance, and generating structured investigation reports.

The platform combines machine learning risk predictions with regulatory document retrieval and LLM-powered report generation, while keeping final investigation decisions under human control.

## Key Features

- **Transaction Risk Prediction:** Machine learning model for transaction risk classification.
- **Transaction Explorer:** Upload CSV files, analyse transactions, and identify model-flagged transactions.
- **Hybrid RAG Pipeline:** Combines BM25 keyword retrieval, BGE-M3 embeddings, Qdrant vector search, and Reciprocal Rank Fusion.
- **Regulatory Research:** Retrieves relevant information from FATF documents.
- **AI Investigation Reports:** Generates structured reports using Google's Gemini models.
- **Multi-Agent Workflow:** Uses LangGraph to orchestrate risk analysis, regulatory research, and report generation.
- **Investigation History:** Persists investigation records using MySQL.
- **Human Review:** Allows investigators to approve, escalate, or leave cases pending.
- **Evaluation Dashboard:** Measures retrieval recall, answer faithfulness, and answer relevance.

## Architecture

```mermaid
flowchart TD
    A[Streamlit Frontend] --> B[FastAPI Backend]

    B --> C[Transaction Analysis]
    C --> D[ML Risk Prediction]

    B --> E[LangGraph Workflow]

    E --> F[Risk Analysis Node]
    F --> G[Regulatory Research Node]
    G --> H[Investigation Report Node]

    H --> I[Gemini LLM]

    G --> J[Hybrid RAG]
    J --> K[BM25 Retrieval]
    J --> L[Qdrant Vector Search]
    L --> M[BGE-M3 Embeddings]
    K --> N[Reciprocal Rank Fusion]
    L --> N
    N --> G

    H --> O[MySQL Database]
    O --> P[Investigation History and Human Review]

    B --> Q[Evaluation Pipeline]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend | FastAPI |
| Machine Learning | Scikit-learn |
| LLM | Google Gemini |
| Agent Orchestration | LangGraph |
| RAG Framework | Custom Hybrid RAG |
| Embeddings | BGE-M3 |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Database | MySQL |
| ORM | SQLAlchemy |
| Testing | Pytest |

## Hybrid RAG Pipeline

The regulatory research pipeline combines two retrieval approaches:

1. **BM25:** Retrieves documents based on keyword relevance.
2. **Vector Search:** Uses BGE-M3 embeddings and Qdrant to retrieve semantically relevant document chunks.
3. **Reciprocal Rank Fusion:** Combines the rankings from both retrieval methods.
4. **Gemini:** Generates answers grounded in retrieved regulatory context.

The regulatory knowledge base currently uses FATF documents.

## LangGraph Investigation Workflow

The investigation workflow consists of three main nodes:

1. **Risk Analysis:** Evaluates transaction features using the trained ML model.
2. **Regulatory Research:** Retrieves relevant regulatory evidence using hybrid search.
3. **Investigation Report:** Generates a structured report containing transaction details, risk assessment, regulatory findings, investigative concerns, missing information, and recommended actions.

## Project Structure

```text
AML-Copilot/
│
├── backend/
│   └── app/
│       ├── agents/
│       ├── api/
│       ├── database/
│       ├── evaluation/
│       ├── ml/
│       ├── rag/
│       ├── services/
│       └── main.py
│
├── frontend/
│   ├── pages/
│   │   ├── 1_Transaction_Explorer.py
│   │   ├── 2_Investigation_Workspace.py
│   │   ├── 3_Investigation_History.py
│   │   └── 4_Evaluation_Dashboard.py
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── qdrant/
│
├── docs/
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd AML-Copilot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS/Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

Configure the following values:

```env
DB_HOST=localhost
DB_PORT=3306
DB_USER=your_mysql_username
DB_PASSWORD=your_mysql_password
DB_NAME=aml_copilot

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit your actual `.env` file or API credentials.

### 5. Prepare MySQL

Create the database:

```sql
CREATE DATABASE aml_copilot;
```

Initialize the application tables:

```bash
python -m backend.app.database.init_db
```

### 6. Prepare regulatory document indexes

Place the required FATF PDF documents in:

```text
data/raw/aml_documents/
```

Build the BM25 index:

```bash
python -m backend.app.rag.bm25_indexer
```

Populate the local Qdrant vector database:

```bash
python -m backend.app.rag.ingest
```

These operations prepare the local retrieval resources required during application startup.

### 7. Start the backend

```bash
uvicorn backend.app.main:app --reload
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

### 8. Start the frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/streamlit_app.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/predict` | Predict individual transaction risk |
| POST | `/predict/batch` | Predict multiple transactions |
| POST | `/predict/csv` | Predict transactions from CSV |
| POST | `/rag/ask` | Ask regulatory questions |
| POST | `/investigate` | Run an investigation |
| GET | `/investigations` | Retrieve investigation history |
| GET | `/investigations/{transaction_id}` | Retrieve investigation details |
| PATCH | `/investigations/{transaction_id}/review` | Update human review |
| POST | `/evaluation/run` | Execute the evaluation pipeline |

Interactive API documentation is available through Swagger UI at `/docs`.

## Evaluation

The project includes an evaluation pipeline covering:

- **Recall@5:** Measures whether relevant regulatory chunks appear in the top five retrieved results.
- **Faithfulness:** Evaluates whether generated answers are supported by retrieved context.
- **Answer Relevance:** Evaluates whether generated answers address the investigator's question.

The current evaluation datasets contain four retrieval questions and three answer-evaluation questions.

The initial evaluation run produced 1.00 average scores across all three metrics. These are preliminary results from a small evaluation set, not evidence of production-level accuracy.

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

The current project test suite contains 31 passing tests.

## Responsible AI and Limitations

- A machine learning prediction is an investigative indicator, not proof of money laundering.
- Regulatory findings should be grounded in retrieved source documents.
- The system distinguishes model predictions, observed transaction information, and regulatory requirements.
- Human investigators retain responsibility for final decisions.
- Evaluation results are preliminary and require broader testing before operational deployment.

## Future Improvements

- Expand regulatory document coverage.
- Improve retrieval quality and evaluation dataset size.
- Add authentication and role-based access control.
- Introduce production monitoring and observability.
- Containerize the application and supporting services.
- Expand testing with realistic investigation scenarios.

## Disclaimer

This project is an AI-assisted investigation prototype intended for educational and research purposes. It is not a replacement for professional financial crime investigation, regulatory compliance procedures, or human decision-making.