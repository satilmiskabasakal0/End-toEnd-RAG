# Gemini RAG Assistant

A professional, production-ready **Retrieval-Augmented Generation (RAG)** system built with **Google Gemini 2.5 Flash**, **ChromaDB**, and **Streamlit**.

This application allows users to upload PDF documents and chat with them using natural language. It features intelligent query expansion, cross-lingual search capabilities, and persistent memory.

## Features

* **Document Management:** Easily upload, process, and delete PDF files via the UI.
* **Modular Architecture:** Clean separation of concerns using `backend.py` (Logic) and `utils.py` (Helpers).
* **Cross-Lingual Search:** Automatically translates and expands queries (e.g., Turkish -> English) to find the best matches in the vector database.
* **Context Aware:** Maintains chat history for a natural conversational flow.
* **Smart Filtering:** Uses distance thresholding to filter out irrelevant information.

## Tech Stack

* **LLM:** Google Gemini 2.5 Flash
* **Embedding Model:** text-embedding-004
* **Vector Database:** ChromaDB (Persistent)
* **Frontend:** Streamlit
* **Package Manager:** uv (or pip)
