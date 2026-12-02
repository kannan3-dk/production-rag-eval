# Production RAG with Rigorous Evaluation

## Project Overview

This project implements a production-oriented Retrieval-Augmented Generation (RAG) system for answering questions from RBI regulatory documents. It combines caching, hybrid retrieval, reranking, confidence-based refusal, and local LLM generation using Ollama. The system also includes an evaluation framework to compare retrieval configurations and measure retrieval quality, answer faithfulness, and refusal performance.

## Architecture

The pipeline follows this sequence:

```text
User Question
     |
     v
    Cache
     |
     v
Hybrid Retrieval
     |
     v
   Reranker
     |
     v
 Confidence Gate
     |
     v
    Ollama
     |
     v
    Trace
     |
     v
   Response
```

## Key Features

- Retrieval from RBI regulatory documents
- Dense and sparse hybrid retrieval
- Cross-encoder reranking
- Confidence-based refusal for insufficient evidence
- Local LLM generation through Ollama
- Query caching
- Execution tracing
- Ablation benchmark for comparing retrieval modes
- Faithfulness and refusal evaluation

## Technology Stack

- Python
- Streamlit
- Ollama
- Qdrant
- BM25
- Sentence Transformers
- PyTorch

## Evaluation Results

# RAG Ablation Study Results

| Configuration    |   Recall@5 (%) |   MRR@5 (%) |   Faithfulness (%) |   Refusal Acc (%) |   Avg Latency (ms) |
|:-----------------|---------------:|------------:|-------------------:|------------------:|-------------------:|
| dense_only       |             85 |        72.1 |                 40 |               100 |               3718 |
| sparse_only      |             95 |        88.8 |                 55 |               100 |               2286 |
| hybrid_no_rerank |             90 |        77.5 |                 55 |               100 |               2492 |
| hybrid_rerank    |             90 |        85   |                 50 |               100 |               4303 |

## Running the Project

### 1. Install dependencies

```powershell
pip install -r requirements.txt
```

### 2. Start Ollama

Make sure Ollama is running and the model configured in your `.env` file is available.

### 3. Launch the application

```powershell
streamlit run app.py --server.fileWatcherType none
```

Open:

```text
http://localhost:8501
```

### 4. Run the evaluation benchmark

Stop Streamlit before running the benchmark.

```powershell
python -m eval.run_ablation
```

## Project Structure

```text
production-rag-eval/
├── app.py
├── src/
├── eval/
├── data/
│   └── eval/
├── screenshots/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Limitations

- Faithfulness is assessed using a local LLM judge, so the score depends on the judge model's reliability.
- Refusal performance can vary between retrieval configurations.
- Evaluation results depend on the documents, questions, and model configuration used.

## Author

KANNAN D
