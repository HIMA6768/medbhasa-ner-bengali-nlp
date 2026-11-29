# MedBhasha — Bengali Clinical NER, Clustering, and Knowledge-Graph RAG

A complete pipeline for Bengali clinical notes, built on the team's own annotated corpus. Three stages in a single runnable notebook: Named Entity Recognition, Note Clustering with a Knowledge Graph, and Retrieval-Augmented Generation.

## Overview

| Stage | Method | Output |
| :--- | :--- | :--- |
| 1.0 NER | BanglaBERT token classification | ner_predictions.csv |
| 2.0 Clustering | Note embedding -> UMAP -> KMeans | cluster_analysis.csv |
| 2.1 Knowledge Graph | NetworkKit, rule-based, LLM-free | kg_with_clusters.pkl |
| 3.0 RAG | Two-agent: BanglaBERT tagging + KG subgraph retrieval | RAG_final_answers.csv |

## Architecture

Query -> AGENT 1 (BanglaBERT NER + Context Filter, Priority: DIAGNOSIS > SYMPTOM > MEDICATION > TEST > DOSAGE > BODY_SITE) -> KNOWLEDGE GRAPH (NetworkKit, entity_to_cluster search) -> AGENT 2 (Return full subgraph of matched cluster) -> Gemini optimisation (Future work)

Design principle: The RAG output is the knowledge-graph subgraph itself. No separate lookup from clustered_notes.csv is used. A future Gemini step will rewrite the subgraph into human-readable text without introducing facts outside the subgraph.

## Repository Structure

TeamName_MedBhasha/
- MedBhasha_TeamName.ipynb (Main notebook, all three stages)
- README.md
- requirements.txt
- Technical_Report.pdf
- data/Final-Perfect-Reannotated.csv
- outputs/ner_predictions.csv, cluster_analysis.csv, RAG_final_answers.csv

## How to Run

Option 1: Google Colab / Kaggle (Recommended)
1. Open MedBhasha_TeamName.ipynb
2. Select Runtime -> Run All
3. Wait approx 15-20 minutes. Three output CSVs are regenerated in outputs/.

Option 2: Local (VS Code)
pip install -r requirements.txt, then run notebook cells sequentially.
GPU recommended for BanglaBERT training and inference.

## Stage 1 - NER with BanglaBERT

Model: BanglaBERT, fine-tuned for token classification.
Labels: DIAGNOSIS, SYMPTOM, MEDICATION, TEST, DOSAGE, BODY_SITE, plus O, in BIO format.
Training data: Final-Perfect-Reannotated.csv - team's own corpus, re-annotated to full guideline compliance.
Inference: Test note whitespace-tokenised, chunked to 120 tokens, first-subword predictions retained.
Example: Rogir jor ebong kashi ache -> jor = B-SYMPTOM, kashi = B-SYMPTOM.

## Stage 2 - Clustering

Embedding: BanglaBERT last hidden state, mean-pooled -> 768-dim per note.
UMAP: 768 -> 20 (n_neighbors=15, min_dist=0.1, random_state=42).
Clustering: KMeans, k=15, random_state=42, n_init=10.

Clustering Decision: HDBSCAN to KMeans
HDBSCAN was evaluated first. It produced a degenerate mega-cluster: Cluster 16 contained approx 16,490 notes (85-90% of corpus), mixing OPD notes, research case reports, and rare diseases. Its subgraph contained hundreds of unrelated entities for common queries.
Decision: HDBSCAN replaced by KMeans (k=15) for final submission. KMeans yields balanced, stable clusters and identical behaviour on train and test.

## Stage 2.1 - Knowledge Graph (NetworkKit)

Library: NetworkKit, selected for scalability to approx 1 million entities.
Construction: Rule-based and LLM-free.
Nodes: Entities reconstructed from BIO tags, with count and label attributes.
Edges: Entity-Entity co-occurrence within same note; Entity -> CLUSTER_X (BELONGS_TO).
Storage: kg_with_clusters.pkl (gpickle).
Graph embedding: NetworkKit native embedding.

## Stage 3 - RAG (Two-Agent)

Agent 1: Query -> BanglaBERT -> BIO -> entities sorted by priority DIAGNOSIS > SYMPTOM > MEDICATION > TEST > DOSAGE > BODY_SITE.
KG Search: Priority-ordered entities searched via entity_to_cluster. First matching entity determines cluster ID. Full subgraph retrieved.
Agent 2: Returns {cluster, subgraph, subgraph_size} as-is. Subgraph is RAG output.
Future: Gemini generate_content / invoke with prompt constrained to subgraph only. Excluded from submitted output to avoid hallucination and keep reproducibility without API key.

## Outputs

ner_predictions.csv: note_id, token, pred_label
cluster_analysis.csv: note_id, cluster_id, note_text
RAG_final_answers.csv: query_id, query_text, cluster, subgraph
Evaluation: Entity-level F1 and NMI/ARI computed by organisers against hidden gold labels. No local values claimed.

## Requirements

torch==2.1.0
transformers==4.36.0
scikit-learn==1.3.2
umap-learn==0.5.5
pandas==2.1.4
numpy==1.26.2
networkkit==11.0
seqeval==1.2.2



## Limitations

- HDBSCAN mega-cluster showed density-based clustering is fragile on mixed OPD and case-report corpus.
- Released test set has no gold labels, so local F1/NMI/ARI cannot be reported.
- RAG returns subgraph without LLM rewriting - precise but not yet conversational.
- Long notes truncated to 128 tokens.
- When entity appears in multiple clusters, first cluster retained.


