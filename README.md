# AmbedkarGPT-Intern-Task

This is a simple RAG-based Q&A system built for the Kalpit AI Intern Assignment.
The system loads Dr. B.R. Ambedkar’s speech, creates embeddings using 
sentence-transformers, stores them in ChromaDB, and uses Mistral-7B via Ollama 
to answer questions.

---

## 🔧 Tech Stack

- Python 3.8+
- LangChain
- ChromaDB (local vector store)
- HuggingFaceEmbeddings (MiniLM-L6-v2)
- Ollama (Mistral 7B LLM)

---

## 📦 1. Setup Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
