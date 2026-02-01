# MediHelp Server

A Flask-based backend server for medical question answering using RAG (Retrieval Augmented Generation).

## Tech Stack

- **Flask**: Web framework for API endpoints
- **LangChain**: Framework for building LLM applications
- **ChromaDB**: Vector database for document storage and retrieval
- **OpenAI GPT-3.5**: Language model for generating answers
- **HuggingFace Instructor Embeddings**: Text embeddings for semantic search
- **PyTorch**: Deep learning framework

## Features

- Question answering API powered by GPT-3.5 Turbo
- Vector-based document retrieval using ChromaDB
- Source attribution for answers
- CORS-enabled for frontend integration

## API Endpoints

### POST `/question`
Submit a medical question and get an AI-generated answer with sources.

**Request:**
```json
{
  "question": "Your medical question here"
}
```

**Response:**
```json
{
  "result": "Answer to your question",
  "sources": "Source documents used"
}
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set your OpenAI API key as an environment variable:
```bash
export OPENAI_API_KEY=your_api_key_here
```

3. Run the server:
```bash
python main.py
```

The server will start on your local IP at port 5000.
