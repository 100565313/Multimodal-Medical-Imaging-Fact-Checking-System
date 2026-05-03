# Multimodal Medical Imaging Fact-Checking System (RAG)

This project presents a Retrieval-Augmented Generation (RAG) system designed for the verification of medical imaging claims using curated biomedical evidence.

It has been developed within the context of the Master's Degree in Machine Learning for Health (UC3M), focusing on reducing hallucinations in Large Language Models (LLMs) when applied to specialized clinical domains.

---

## 1. Introduction

Fact-checking in medical imaging is particularly challenging due to the technical nature of the domain and the risk of unreliable outputs from generative models.

This system addresses these challenges by:
- Restricting the LLM to evidence retrieved from a curated corpus
- Enforcing a structured reasoning process
- Providing transparent outputs with traceable sources
- Supporting multilingual input (English and Spanish)

---

## 2. System Architecture

The system follows a modular pipeline:

User Claim  
→ Language Detection and Translation (optional)  
→ Retrieval (Dense / BM25 / Hybrid)  
→ Modality-aware Filtering and Reranking  
→ LLM-based Fact-Checking  
→ Confidence Score Estimation  
→ Final Output (Verdict + Explanation + Evidence + Sources)

---

## 3. Project Structure

.
├── app.py                     # User interface (Streamlit)  
├── rag_pipeline.py            # Core pipeline (retrieval, generation, scoring)  
├── prompts.py                 # Prompt design and output parsing  
├── translation.py             # Multilingual processing  
├── evaluate.py                # Evaluation pipeline  
├── evaluation_dataset.py      # Benchmark dataset  
├── indexer.py                 # Corpus chunking and embedding  
├── collector.py               # Corpus collection orchestrator  
├── scraper_pubmed.py          # PubMed data extraction  
├── scrapy_medline.py          # MedlinePlus web crawler  
├── config.py                  # Global configuration parameters  
├── utils.py                   # Shared utilities and data structures  
└── output/                    # Generated data (corpus, embeddings, results)

---

## 4. Corpus Construction

The system relies on a curated corpus of medical imaging documents obtained from:

- MedlinePlus (patient-oriented, structured content)
- PubMed (scientific articles and abstracts)

Each document is stored in JSONL format and includes:
- Title
- Abstract or structured sections
- Imaging modality (CT, MRI, ultrasound, X-ray, nuclear)
- Metadata (PMID, journal, publication year, etc.)

The collection process enforces:
- Minimum content quality thresholds
- Modality relevance filtering
- Deduplication of records

---

## 5. Indexing and Representation

Documents are transformed into a retrieval-ready format through:

1. Text segmentation into semantic chunks
2. Embedding using SentenceTransformers
3. Storage in a vector database (ChromaDB)

Each chunk retains metadata for traceability.

---

## 6. Retrieval Strategies

The system supports multiple retrieval approaches:

- Dense retrieval (semantic similarity)
- BM25 (lexical matching)
- Hybrid retrieval (combination of both)
- Reranking based on modality relevance

---

## 7. Fact-Checking Module

The verification step is performed by an LLM constrained through a carefully designed prompt.

Key properties:
- Uses only retrieved evidence
- External knowledge is not allowed
- Structured reasoning is enforced

Possible outputs:
- TRUE
- FALSE
- NOT ENOUGH INFORMATION

A conservative strategy is applied, prioritizing NOT ENOUGH INFORMATION when evidence is insufficient.

---

## 8. Multilingual Support

The system supports English and Spanish:

- Claims are translated to English before retrieval
- Outputs are translated back to the original language

---

## 9. Confidence Score

A confidence score is computed based on:

- Maximum retrieval score
- Average retrieval score
- Number of retrieved chunks

This score is heuristic and not a calibrated probability.

---

## 10. Evaluation

The system is evaluated on a balanced dataset including:

- TRUE claims
- FALSE claims
- NOT ENOUGH INFORMATION claims

Metrics:
- Accuracy
- Macro F1-score
- Precision and recall per class

---

## 11. Limitations

- Dependency on corpus quality
- Sensitivity to retrieval errors
- Non-calibrated confidence score
- Limited dataset size

---

## 12. Future Work

- Cross-encoder reranking
- Larger corpus
- Confidence calibration
- Domain-specific model fine-tuning

---

## 13. Usage

Corpus collection:
    python collector.py

Index construction:
    python indexer.py

Evaluation:
    python evaluate.py --strategy hybrid_rerank

Application:
    streamlit run app.py

---

## 14. Authors

- Irene Alférez Gómez  
- Mónica Higueras García  
- Elena Navarro Alfaro  

---

## 15. Disclaimer

This system is intended for research purposes only.  
It is not a medical device and must not be used for clinical decision-making.
