# 📄 Document Intelligence Tool

An AI-powered web application that lets you upload any business document and ask questions about it in natural language.

## What it does
- Upload any PDF document
- Ask questions about the document content
- Get accurate AI-powered answers with source citations
- Built with RAG (Retrieval Augmented Generation) architecture

## Tech Stack
- **LangChain** — AI application framework
- **Groq + Llama 3.3** — Large Language Model
- **Google Gemini Embeddings** — Vector embeddings
- **ChromaDB** — Vector database
- **Streamlit** — Web interface
- **Python** — Core language

## How it works
1. PDF is loaded and split into chunks
2. Chunks are converted to vectors using Google embeddings
3. Vectors stored in ChromaDB
4. User question is matched against vectors to find relevant chunks
5. Relevant chunks sent to Llama AI with the question
6. AI generates accurate answer based on document content
