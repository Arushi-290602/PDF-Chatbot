# PDF Chatbot

Chat with any PDF using a local LLM — no API keys, nothing leaves your machine.

Built with LangChain, Qdrant, Ollama, and Streamlit.

---

## What it does

Upload a PDF and ask questions about it. It remembers the conversation, so follow-up questions like "what about the next section?" or "can you elaborate on that?" work as expected.

If you ask something that isn't in the PDF, it won't try to make something up — it'll just tell you it can't find that in the document.

## Setup

You'll need [Ollama](https://ollama.com) running locally. Once that's done, pull the two models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

Then install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Running it

```bash
streamlit run app.py
```

Goes up at `http://localhost:8501`. Upload a PDF from the sidebar and start chatting.


## Tweaking things

Everything configurable is at the top of `app.py`:

```python
EMBED_MODEL     = "nomic-embed-text"
LLM_MODEL       = "llama3.2:1b"
CHUNK_SIZE      = 1000
CHUNK_OVERLAP   = 200
TOP_K           = 4
SCORE_THRESHOLD = 0.5
```

`SCORE_THRESHOLD` controls how strict the "stay on topic" behavior is. Higher = stricter. If it's refusing to answer things that are clearly in the PDF, lower it a bit.

Want a better model? Swap `llama3.2:1b` for anything you have in Ollama — `llama3.2:3b`, `mistral`, `gemma3`, etc. Bigger models follow instructions better and are less likely to go off-script.

## Persistent vector store

By default Qdrant runs in-memory, so the index is gone when the app restarts. If you want it to persist:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Then in `build_chain()`, change `location=":memory:"` to `url="http://localhost:6333"`.

## Stack

- **LLM** — Llama 3.2:1b via Ollama
- **Embeddings** — nomic-embed-text via Ollama
- **Vector DB** — Qdrant
- **RAG** — LangChain LCEL
- **UI** — Streamlit
