# 🏥 Medical RAG System

A Retrieval-Augmented Generation (RAG) system that allows users to ask medical questions and retrieve relevant information from a medical question-answer dataset.

## 🚀 Project Overview

This project implements a complete RAG pipeline:

1. Download medical dataset
2. Perform data cleaning
3. Explore the dataset
4. Prepare documents
5. Split documents into chunks
6. Generate embeddings
7. Store embeddings using FAISS
8. Retrieve relevant medical documents
9. Generate answers using Groq LLM

## 🧠 Architecture

User Question
      ↓
Query Processing
      ↓
Sentence Transformer Embeddings
      ↓
FAISS Vector Search
      ↓
Relevant Medical Documents
      ↓
Groq LLM
      ↓
Generated Answer

## 🛠️ Technologies Used

- Python 3.12
- Pandas
- Sentence Transformers
- FAISS
- PyTorch
- Groq API
- python-dotenv
- Pydantic
- NumPy

## 📂 Project Structure

```text
project-rag/
│
├── data/
│   ├── documents/
│   ├── medquad.csv
│   └── medquad_clean.csv
│
├── .env
├── .gitignore
├── requirements.txt
│
├── download_dataset.py
├── eda.py
├── clean_data.py
├── prepare_documents.py
├── chunk_documents.py
├── create_embeddings.py
└── rag.py

##Technologies Used
* Python 3.12
* Pandas
* NumPy
* Sentence Transformers
* FAISS
* PyTorch
* Groq API
* python-dotenv
* Pydantic


##Project Structureproject-rag/
│
├── data/
│   ├── documents/
│   ├── vectorstore/
│   ├── medquad.csv
│   └── medquad_clean.csv
│
├── .env
├── .gitignore
├── requirements.txt
├── README.md
│
├── download_dataset.py
├── eda.py
├── clean_data.py
├── prepare_documents.py
├── chunk_documents.py
├── create_embeddings.py
└── rag.py

DATA PROCESSING PIPELINE 
1.Dataset
The project uses a medical question-answer dataset.

The original dataset is stored as:
data/medquad.csv

2.