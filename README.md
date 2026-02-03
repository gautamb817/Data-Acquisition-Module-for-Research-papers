# 📊 Data Acquisition for Research Papers

## 📌 Overview

This project aims to **automate the acquisition, parsing, and structuring of academic research papers** from open-access sources.  
It provides a scalable pipeline that fetches metadata, retrieves PDFs, extracts meaningful text, and converts unstructured research papers into **clean, machine-readable structured data**.

The system is designed with **research automation, data engineering, and future AI/ML applications** in mind.

---

## 🎯 What We Aim to Do

- Automatically **discover relevant research papers** based on a keyword and time range  
- Reliably **identify open-access PDFs** using trusted scholarly APIs  
- **Extract and clean text** from academic PDFs  
- Convert unstructured research papers into **structured, analyzable formats (JSON)**  
- Lay a foundation for:
  - Literature review automation  
  - Knowledge graph construction  
  - NLP / LLM training pipelines  
  - Research trend analysis  

---

## 🛠️ How We Have Done It

The pipeline is implemented as a **Streamlit-based interactive application** and follows a three-stage architecture:

### Stage 1: Paper Discovery
- Uses **Crossref API** to search scholarly metadata  
- Filters papers by keyword relevance and publication year  
- Uses **Unpaywall API** to resolve open-access PDF links  

### Stage 2: PDF Retrieval & Parsing
- Downloads PDFs asynchronously for efficiency  
- Extracts raw text using **PyMuPDF**  
- Handles network failures, invalid PDFs, and size constraints gracefully  

### Stage 3: Text Cleaning & Structuring
- Cleans extracted text for noise and formatting issues  
- Segments papers into Introduction, Body, and Conclusion  
- Extracts **key terms** using NLP techniques (NLTK)  
- Outputs structured JSON suitable for analysis and ML workflows  

---

## 🧠 What We Aim to Inculcate

- Automation-first research workflows  
- Scalable data acquisition practices  
- Clean separation of concerns  
- Responsible API usage  
- Reproducible research engineering  
- Strong foundations in async programming, NLP, and data pipelines  

---

## 🚀 Where We Are Going With This

Future directions include:

- Semantic section detection  
- Citation and reference graph extraction  
- Vector embeddings and semantic search  
- LLM-powered summarization and Q&A  
- Domain-specific research corpus creation  
- Automated research trend and gap analysis  

The long-term vision is to **reduce the manual overhead of research** and enable faster, data-driven scientific exploration.

---

## ▶️ Running the Application

```bash
streamlit run gui.py
```

---

## 📁 Repository Philosophy

Only **source code** is version-controlled.  
Generated data, PDFs, logs, environments, and secrets are intentionally excluded.

---

## 📄 License

Intended for **educational and research purposes**.  
API usage must comply with Crossref and Unpaywall terms of service.
