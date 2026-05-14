# LangChain Demo

Small LangChain playground for trying common LLM and RAG workflows. The project
loads local text, splits it into chunks, creates embeddings with OpenAI or
Hugging Face models, stores vectors in FAISS or Chroma, and uses retrievers to
answer questions with context. It also includes simple examples for chat prompts,
translation, JSON splitting, and an optional Streamlit UI for asking questions in
the browser.

## Project Modules

- `main.py` - app entry point.
- `examples/` - runnable examples for AI chat, retrieval, Hugging Face embeddings,
  JSON splitting, and text similarity.
- `utils/models.py` - chat and embedding model factories.
- `utils/vector_stores.py` - FAISS and Chroma vector store builders.
- `utils/document_loaders.py` - PDF, text, and web document loaders.
- `utils/text_splitters.py` - document chunking helpers.
- `utils/chat_prompts.py` - prompt templates for chat and retrieval examples.
- `ui/` - Streamlit UI helpers.
- `config.py` - environment loading and model configuration.

## Requirements

- Python 3.13+
- uv
- OpenAI API key
- Optional Hugging Face token

## Setup

Install dependencies.

```bash
uv sync
```

Create `.env`.

```bash
cp .env.example .env
```

Add your keys to `.env`.

```bash
OPENAI_API_KEY=your_openai_api_key
HF_TOKEN=your_hugging_face_token
```

Create files for local examples. Paths are configured in `config.py`.

```text
txt/test.txt
pdf/test.pdf
```

## Run

Main command.

```bash
uv run python main.py
```

Streamlit UI.

```bash
uv run streamlit run main.py
```

Open:

```text
http://localhost:8501
```

## Useful Commands

Format code use ruff:
```bash
uv run ruff format .
```

Lint code:
```bash
uv run ruff check .
```

Type check:
```bash
uv run mypy .
```

## Notes

- `config.py` contains local text and PDF file paths.
- FAISS indexes can be saved locally and removed when you want to rebuild them.
- Streamlit reruns the app script on UI interactions, so use submit buttons for
  expensive LLM calls.
