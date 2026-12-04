# FinSight

Deterministic financial research agent over Indian company annual reports (TCS, Infosys, Angel One, Motilal Oswal; FY24–FY26). Combines PostgreSQL hybrid retrieval with Python `Decimal` arithmetic and PDF page-level citations.

## Why FinSight

- **No LLM math errors:** Standard chatbots guess or miscalculate numbers from 300-page annual reports; FinSight queries normalized SQL rows and computes ratios in Python `Decimal`.
- **Auditable answers:** Every narrative claim and financial metric cites the exact PDF filename and page number so you can verify it in seconds.
- **Accounting-aware guardrails:** Separates IT services financials from Ind AS Division III broking statements, returning `NOT_APPLICABLE` for broking operating profit instead of forcing a wrong number.
- **Fast cross-company checks:** Compares margins, ROE, YoY growth, and risk disclosures across TCS, Infosys, Angel One, and Motilal Oswal without manually digging through multiple PDFs.

## How It Works

1. **Scope Guard:** Rejects unsupported companies, fiscal years, and quarterly queries before invoking the LLM.
2. **Structured Metrics (`Decimal`):** Pulls canonical line items from PostgreSQL and computes margins, ROE, debt-to-equity, YoY growth, and CAGR in Python `Decimal`. Ind AS Division III broking operating profit returns `NOT_APPLICABLE`.
3. **Hybrid Retrieval:** Searches 4,546 annual-report chunks in PostgreSQL 16 (`pgvector` HNSW cosine similarity on `BAAI/bge-small-en-v1.5` + GIN `tsvector` keyword search) merged via Reciprocal Rank Fusion (RRF) with PDF page citations.

## Evaluation (`data/eval_results.json`)

- **Overall accuracy:** 35/35 (100.0%) — `dev`: 25/25, `test`: 10/10
- **PDF page recall:** 100.0% (13/13 narrative and multi-hop queries)
- **Out-of-scope refusal rate:** 11.4% (4/4 unanswerable queries refused)
- **Latency:** P50 `7.6s` | P95 `20.6s`

| Category | Passed |
| :--- | ---: |
| `numeric_lookup` | 10/10 |
| `ratio_computation` | 8/8 |
| `text_retrieval` | 7/7 |
| `multi_hop_compare` | 6/6 |
| `unanswerable` | 4/4 |

## Setup & Usage

### 1. Start Database & Install Dependencies

Start PostgreSQL 16 with `pgvector`, create a virtual environment, and install required packages:

```powershell
docker compose up -d
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install psycopg[binary] pgvector pymupdf pyyaml sentence-transformers langchain-text-splitters langchain-core langgraph langchain-google-genai python-dotenv fastapi uvicorn
```

### 2. Configure Environment & Ingest Data

Create a `.env` file with your Gemini API key and run the ingestion pipeline to populate structured metrics and hybrid search chunks:

```powershell
@'
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key
'@ | Set-Content -Encoding ascii .env

python scripts/ingest_phase2.py
```

### 3. Run the API & Query

Launch the FastAPI server:

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, query the endpoints:

```powershell
# Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# Fetch canonical structured metrics directly
Invoke-RestMethod -Uri "http://127.0.0.1:8000/metrics/TCS/FY24" -Method Get

# Ask a research question (supports numeric lookups, ratios, narrative search, and comparisons)
$body = @{ question = "Compare TCS and Infosys ROE in FY24 and summarize TCS AI strategy." } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" -Method Post -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

## Testing & Evaluation

### Offline Unit Tests

Run the offline unit test suite (verifies `Decimal` ratio math, Ind AS Division III `NOT_APPLICABLE` handling, scope guard rules, and RRF scoring without hitting external APIs):

```powershell
python -m unittest discover -s tests -v
```

### End-to-End Benchmark Suite

Run the 35-question evaluation suite against the live database and LLM (use `--delay` on free-tier API keys to avoid rate limits):

```powershell
# Run held-out test split only (10 questions)
python -m scripts.eval --split test --delay 4.5

# Run full benchmark (35 questions: dev + test) and save report
python -m scripts.eval --split all --delay 4.5 --out data/eval_results.json
```

## Project Structure

```text
FinSight/
├── config/          Report section boundaries
├── data/            Source data and evaluation results
├── scripts/         Ingestion, validation, and evaluation
├── sql/             PostgreSQL schema
├── src/             Research agent, tools, and API
├── tests/           Offline unit tests
└── docker-compose.yml
```