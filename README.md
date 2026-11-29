# 🩺 MedBhasha — Bengali Clinical NER + Graph-Based RAG

[[Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[[PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[[Transformers](https://img.shields.io/badge/🤗_Transformers-BanglaBERT-yellow.svg)](https://huggingface.co/csebuetnlp/banglabert)
[[License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[[ComSys](https://img.shields.io/badge/ComSys-Round_2-orange.svg)](https://github.com/HIMA6768/medbhasa-ner-bengali-nlp)
[[Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)](https://github.com/HIMA6768/medbhasa-ner-bengali-nlp)
[[Dataset](https://img.shields.io/badge/Dataset-18,901_Notes-blueviolet.svg)](data/)

> **No embedding retrieval. NER + Priority + Subgraph + Cluster.**
>
> Bengali clinical notes are code-mixed (Bengali + English + Number). Normal embedding RAG confuses **জ্বর (fever)** with **জ্বালাপোড়া (burning)** — because their vectors are too close.
> MedBhasha fixes it by **removing vector similarity from retrieval** and using exact entity matching instead.

---

## ✨ Key Results

| Metric | Value |
| :--- | :--- |
| **Accuracy** | **0.9500** |
| **Weighted F1** | **0.9492** |
| **Macro F1** | **0.8001** |
| **B- Tags F1** | **0.87 – 0.94** |
| **RAG Coverage** | **26 / 30 queries** |
| **Test Notes** | **1,691** |
| **Training Notes** | **18,901** |
| **Total Tokens** | **932,045** |

---

## 🧠 How It Works

### Architecture — 3 Phases

```mermaid
flowchart LR
    A[📝 Bengali Clinical Note<br/>Code-Mixed] --> B[Phase 1: BanglaBERT NER<br/>Token Classification]
    B --> C[Phase 2: Clustering<br/>BERT 768 + KG 128 = 896<br/>UMAP 20 → HDBSCAN / KMeans-15]
    C --> D[Phase 3: RAG - 2 Agents<br/>Agent1: NER + Priority<br/>Agent2: Subgraph + Cluster]
    D --> E[✅ Final Answer<br/>Top 3 Notes - Hallucination Free]
```

### RAG Flow — No Vector Search

```mermaid
flowchart TD
    Q[❓ Query: রোগীর জ্বর এবং কাশি আছে] --> NER[BERT NER<br/>জ্বর = SYMPTOM<br/>কাশি = SYMPTOM]
    NER --> PRI[⚡ Priority Filter<br/>DIAGNOSIS > SYMPTOM > MEDICATION]
    PRI --> SUB[🕸️ Subgraph Search<br/>kg_networkkit.pkl<br/>1-hop neighbours]
    SUB --> CLU[🎯 Best Cluster<br/>cluster_analysis.csv]
    CLU --> RET[📄 Top 3 Notes Retrieved]
    RET --> OUT[✅ Final Output]
```

### Why Not Normal RAG?

```mermaid
flowchart LR
    subgraph NormalRAG[❌ Normal Embedding RAG]
        A1[জ্বর] --- A2[জ্বালাপোড়া]
        A1 --- A3[Similar Vector]
        A2 --- A3
    end
    subgraph MedBhasha[✅ MedBhasha]
        B1[জ্বর = SYMPTOM] --> B2[Exact Match]
        B2 --> B3[Correct Cluster]
    end
```

---

## 📁 Repo Structure

```bash
medbhasa-ner-bengali-nlp/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── MedBhasha_Main.ipynb
├── src/
│   ├── rag_function.py          # rag_answer(query)
│   ├── run_rag_queries.py       # 30 queries -> RAG_final_answers.csv
│   └── eda_report.py
├── data/
│   ├── Final_train_dataset_part1_of_5.csv
│   ├── Final_train_dataset_part2_of_5.csv
│   ├── Final_train_dataset_part3_of_5.csv
│   ├── Final_train_dataset_part4_of_5.csv
│   └── Final_train_dataset_part5_of_5.csv
├── reports/
│   ├── MedBhasha_Technical_Report_Revised.pdf
│   ├── EDA-Report-Final.pdf
│   └── Strength_Weakness_Slide.pptx
└── outputs_sample/
    ├── ner_predictions_sample.csv
    └── RAG_final_answers_sample.csv
```

---

## 📊 Dataset

| File | Rows | Notes | Description |
| :--- | :--- | :--- | :--- |
| `Final_train_dataset_part1_of_5.csv` | 156,655 | 3,781 | Part 1 |
| `Final_train_dataset_part2_of_5.csv` | 182,254 | 3,781 | Part 2 |
| `Final_train_dataset_part3_of_5.csv` | 187,752 | 3,781 | Part 3 |
| `Final_train_dataset_part4_of_5.csv` | 205,845 | 3,781 | Part 4 |
| `Final_train_dataset_part5_of_5.csv` | 199,539 | 3,777 | Part 5 |
| **Total** | **932,045** | **18,901** | **Full dataset** |

> Dataset is split into 5 parts because GitHub has a 100 MB file limit. No note is split across parts.

**Recombine:**
```python
import pandas as pd, glob
files = sorted(glob.glob("data/Final_train_dataset_part*_of_5.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
# 932,045 rows, 18,901 notes
```

**Columns:** `note_id, token, tag` — BIO format
**Entity Types:** `DIAGNOSIS, SYMPTOM, MEDICATION, TEST, DOSAGE, BODY_SITE, TEMPORAL, TEST_RESULT, PROCEDURE, NEGATION_UNCERTAINTY`

**Sources:** Europe PMC + PubMed → adapted to Bengali code-mixed clinical style

---

## 🚀 Quick Start

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Recombine Dataset (if needed)
```bash
python src/recombine.py
```

### 3. Run RAG
```python
from src.rag_function import rag_answer

out = rag_answer("রোগীর জ্বর এবং কাশি আছে।")
print(out["entities"])  # [('জ্বর','SYMPTOM'), ('কাশি','SYMPTOM')]
print(out["cluster"])   # e.g. 3
print(out["final_output"])
```

### 4. Run All 30 Queries
```bash
python src/run_rag_queries.py
# Output: RAG_final_answers.csv
```

### 5. Train (Optional)
Open `notebooks/MedBhasha_Main.ipynb` on Kaggle — BanglaBERT training, 3 epochs, batch 32, max_len 128.

---

## 📈 EDA Highlights

- **Avg Note Length:** 49.31 tokens (Median 51, Min 4, Max 256)
- **O-tag:** 68.41% — class imbalance is high
- **Top Entity:** TEMPORAL (70,830 spans) > DIAGNOSIS (41,681) > BODY_SITE (27,479)
- **Rare Entities:** MEDICATION (5,433) & DOSAGE (4,949) — low support

---

## ✅ Strengths

- **Graph-based NER, not embedding search** — exact entities + knowledge graph
- **No similar-embedding confusion** — জ্বর vs জ্বালাপোড়া no longer mixed
- **Hallucination-free** — retrieved notes themselves are the answer
- **Clinical priority** — DIAGNOSIS > SYMPTOM > MEDICATION
- **Fast & lightweight** — LLM-free, O(1) cluster lookup, no API cost

## ⚠️ Weaknesses

- **HDBSCAN failed** — Cluster 16 holds ~40% notes (mega-cluster)
- **Retrieval too broad** for mega-cluster queries
- **Rare I- tags low recall** — I-PROCEDURE F1 0.00, I-MEDICATION 0.43 (support 30–58)
- **No fluent answer yet** — returns notes, LLM generator is future work

> **Bottom line:** Strength = exact graph-based NER retrieval. Weakness = HDBSCAN clustering — fixable, not architectural.

---

## 🔮 Future Work

- [ ] Targeted augmentation + class-weighted loss / CRF for rare I- tags
- [ ] Split Cluster 16 + 1-hop subgraph filtering
- [ ] Grounded LLM Generator (top 3 notes only as context)
- [ ] **MedGraphDB** — regional-first NER graph DB (RocksDB + PC-RAG) for Bengali / Hindi / English

---

## 📄 Reports

- [Technical Report (Revised)](reports/MedBhasha_Technical_Report_Revised.pdf) — Full process, exact F1 numbers
- [EDA Report](reports/EDA-Report-Final.pdf) — Dataset analysis
- [Strength & Weakness Slide](reports/Strength_Weakness_Slide.pptx) — 1-slide summary

---

## 🤝 Contributing

PRs welcome! For major changes, open an issue first.

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

<p align="center">
  <b>Built for ComSys nlp hackathon  • Bengali Clinical NLP • MedBhasha</b><br/>
  <i>Beyond Embeddings: Subgraph + Cluster RAG for Bengali Clinical Text</i>
</p>

