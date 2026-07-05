# 📚 FinRAG — Local Finance Book RAG Agent

A fully **local** Retrieval-Augmented Generation (RAG) system to ask
natural-language questions about a library of personal-finance books
(**PDF format only**). It uses a **local HuggingFace embedding model**, a
**persistent ChromaDB** vector store, and a **LangGraph ReAct agent** running on a
**local Ollama LLM** — nothing leaves your machine.

---

## ✨ Features

- 🔒 **100% local & offline** — embeddings, vector DB, and LLM run on your machine.
- 🧠 **ReAct agent** (LangGraph) that picks the right tool per question.
- 💬 **Short-term conversational memory** via LangGraph checkpointer + `thread_id`.
- 🔎 **Semantic search** (cosine similarity, top-k = 8) across all books.
- 🎯 **Filtered search** by book title and/or author.
- 📖 **Library overview** listing all books, authors, and chapter indexes.


### The 3 Agent Tools

| Tool | What it does |
|------|--------------|
| `list_books_info` | Lists every book, its author, and chapter/index summary. |
| `text_search` | Cosine semantic search across all books — returns top 8 passages. |
| `filtered_search` | Cosine search restricted to a named book and/or author. |

---

## 🗂️ Project Structure

```
finrag/
├── models/                      # local HuggingFace embedding model
├── data/                        # source books — PDF only, named <author>-<book>.pdf
├── chroma_db/                   # persisted vector DB (created by ingest.py)
├── config.py                    # paths, collection name, constants
├── embeddings.py                # loads the local embedding model
├── ingest.py                    # loads/chunks PDFs -> embeds -> ChromaDB
├── search.py                    # cosine_search / metadata_search helpers
├── tools.py                     # the 3 LangChain tools
├── agent.py                     # ReAct agent + memory + ask()/asks()
├── pyproject.toml
└── README.md
```
> ⚠️ Adjust to match your actual repo.

---

## ✅ Prerequisites

- **Python 3.9+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) **or** pip
- **[Ollama](https://ollama.com/download)** installed and running
- ~8 GB free RAM (for the `llama3.1` 8B model)
- The local **embedding model** downloaded into `models/`

---

## 🚀 Setup

### 1. Clone the repo
```bash
git clone <your-repo-url>
cd finrag
```

### 2. Install dependencies

Choose **one** of the two options below.

<details open>
<summary><b>Option A — using uv (recommended)</b></summary>

```bash
# Creates the venv and installs everything from pyproject.toml / uv.lock
uv sync
```

`uv` automatically creates a `.venv` and installs all locked dependencies.
To run any command inside that environment, prefix it with `uv run`
(e.g. `uv run python ingest.py`), or activate it:
```bash
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```
</details>

<details>
<summary><b>Option B — using pip</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# Install the project (reads dependencies from pyproject.toml)
pip install -e .
```
</details>

### 3. Install ChromaDB + LangChain-Chroma separately

> These two packages are **not** in `pyproject.toml` and must be installed
> directly (pick the line matching your setup):

```bash
# If you used uv:
uv pip install chromadb langchain-chroma

# If you used pip:
pip install chromadb langchain-chroma
```

### 4. Install & start Ollama, then pull the model
```bash
# Install Ollama from https://ollama.com/download
ollama serve                     # start the server (if not already running)
ollama pull llama3.1:latest      # the agent's LLM (~4.7GB)
```

### 5. Download the local embedding model
Place the embedding model files into the `models/` directory.
```bash
# Example (adjust repo id + target path to your model):
huggingface-cli download <embedding-model-repo> --local-dir models/<model-name>
```
> ⚠️ Replace with your actual embedding model source/path.

### 6. Add your books

Only **PDF** files are supported, and each file **must** follow this exact naming
convention so the ingester can parse the author and title:

```
<author_name>-<book_name>.pdf
```

Place them in the `data/` folder. Examples:

```
data/
├── Ramit_Sethi-I_Will_Teach_You_To_Be_Rich.pdf
├── Robert Kiyosaki-Rich_Dad_Poor_Dad.pdf
└── Dave_Ramsey-The Total Money Makeover.pdf
```

> ⚠️ **Naming matters:** the text **before the first dash** is treated as the
> **author name**, and everything **after it** as the **book title**. Files that don't
> match this pattern (or aren't `.pdf`) will be skipped/ingested incorrectly.

### 7. Build the vector database (one-time)
```bash
# uv:
uv run python ingest.py
# pip (venv activated):
python ingest.py
```
This chunks the PDFs, embeds them locally, and persists to `chroma_db/`.
Re-run only when you add or change books.

---

## 💬 Usage

### Run the demo
```bash
# uv:
uv run python agent.py
# pip:
python agent.py
```

### In Python / Jupyter
```python
from agent import ask, asks

# Clean answer (production)
ask("What books are available?", thread_id="chat1")

# Same thread_id keeps conversational memory
ask("What does Ramit Sethi say about automatic investing?", thread_id="chat1")
ask("Summarize what you just told me", thread_id="chat1")

# Verbose ReAct trace (debugging)
asks("What does Dave Ramsey say about the debt snowball?", thread_id="debug1")
```

### `ask()` vs `asks()`

| Function | Purpose | Output |
|----------|---------|--------|
| `ask()`  | Normal use | Final answer only |
| `asks()` | Debugging  | Streams every agent/tool step (ReAct trace) |

---

## 🧠 How Memory Works

Short-term memory uses LangGraph's `MemorySaver` checkpointer + a **`thread_id`**:

- **Same `thread_id`** → agent remembers the prior conversation.
- **New `thread_id`** → fresh conversation.
- Memory is **in-process** and clears on restart (swap in a SQLite checkpointer for persistence).

---

## 🔧 Configuration

LLM (in `agent.py`):
```python
llm = ChatOllama(model="llama3.1:latest", temperature=0, num_ctx=4096)
```

Paths / collection name live in `config.py`.

---

## 🩹 Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `does not support tools (400)` | Base model, no tool template | Use an instruct model (`llama3.1:latest`) |
| Malformed JSON tool calls | Over-quantized model (`q2_K`) | Use a bigger / higher-quality model |
| `GraphRecursionError` (loop) | Weak model won't stop | Use `llama3.1:latest` |
| `NotOpenSSLWarning` (macOS) | LibreSSL vs OpenSSL | Harmless — ignore |
| Connection refused to Ollama | Server not running | `ollama serve` |
| Empty search results | DB not built | Run `ingest.py` |
| Book not found / wrong author | Filename doesn't match convention | Rename to `<author_name>_<book_name>.pdf` |
| Non-PDF file ignored | Only PDF is supported | Convert the file to PDF first |


---

## 📝 Notes

- All processing is local — nothing is sent to external servers.
- `chromadb` + `langchain-chroma` are installed **outside** `pyproject.toml` (see Step 3).
- Filtered search needs exact book/author strings — use `list_books_info` to see stored names.
- Only **PDF** files are supported; each must be named `<author_name>_<book_name>.pdf`.
- The author and title shown by `list_books_info` are derived from the filename,
  so accurate naming ensures accurate metadata and filtered search.

---

## 📄 License

> ⚠️ Add your license here (e.g., MIT).
