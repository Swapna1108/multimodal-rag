# 🌸 AskMyPDF — Multimodal RAG System

> An intelligent document question-answering system that understands both text and images inside PDFs.

---

## 🧠 What it does

AskMyPDF lets you upload any PDF and ask natural language questions about it. Unlike basic PDF chatbots that only handle plain text, this system extracts and understands **both text and visual content** (diagrams, charts, figures) from your document.

---

## ✨ Features

- 📄 Upload any PDF and index it instantly
- 🖼️ Extracts real diagrams and figures
- 💬 Chat-style interface with streaming responses
- 📊 Confidence score for every answer
- 📖 Source page citations
- 🔒 Fully local — no data sent to any server

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Document Processing | PyMuPDF |
| Text Embeddings | sentence-transformers |
| Vector Database | ChromaDB |
| LLM | Llama 3.2 via Ollama |
| Frontend | Streamlit |

---

## 🚀 How to run

1. Clone the repo
2. Create virtual environment and activate it
3. Run `pip install -r requirements.txt`
4. Install Ollama from https://ollama.com and run `ollama pull llama3.2:3b`
5. Run `streamlit run app.py`

---

## 🎓 Built by

SWAPNA K.D — 
Final Year B.E. CSE (AI/ML)  
Rajeev Institute of Technology, Hassan  
VTU Belagavi