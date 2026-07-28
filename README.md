<div align="center">

# 📄 ArXiv RLM Synthesizer

**Automated literature reviews powered by Recursive Language Model architecture**

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![Groq](https://img.shields.io/badge/LLM-Groq%20%2F%20Llama%203.3%2070B-orange?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-RLM-purple?style=flat-square)
![Frameworks](https://img.shields.io/badge/Frameworks-None-green?style=flat-square)

*Give it a topic. Get back a structured, multi-section literature review — no RAG, no agent framework, no shortcuts.*

</div>

---

## What Is This?

This project takes a research topic, fetches relevant papers from ArXiv, and produces a structured literature review using a **Recursive Language Model (RLM)** reasoning loop.

The LLM doesn't receive papers in its prompt. It writes Python code to operate on them, executes that code inside a sandboxed environment, observes the output, and decides its next move — looping until it has enough to write a complete review.

---

## The Architecture: RLM vs RAG

Most LLM pipelines today use **RAG (Retrieval-Augmented Generation)**. RLM is a fundamentally different approach proposed by Alex Zhang et al. Understanding the difference is key to understanding this project.

### How RAG Works

```
User query
    ↓
Embed query as vector
    ↓
Retrieve top-k most similar chunks from vector index
    ↓
Stuff chunks into LLM prompt
    ↓
LLM generates answer from what it was given
```

The LLM is **passive**. It only sees what the retriever decides to give it. If the answer requires reasoning across multiple documents, or the relevant chunks didn't score high on similarity, RAG misses it.

**RAG failure modes:**
- Retrieval is a one-shot decision made before any reasoning happens
- Chunking destroys cross-document relationships
- The model fills gaps in retrieved context with hallucination
- No mechanism for the model to say "I need to look at section 3 and section 11 together"

### How RLM Works

```
User query
    ↓
Dataset stored as Python variable in REPL environment
    ↓
Main LLM observes environment state + available functions
    ↓
LLM writes Python code → executed in REPL → output returned
    ↓
LLM observes output → writes next code → executes → observes
    ↓
Loop continues until LLM calls FINAL() with complete answer
         ↕
    llm_batch() — sub-LLMs process chunks in parallel
    results returned as list, never enter main context
```

The LLM is **active**. It steers its own search strategy. The dataset never enters the LLM's prompt — the LLM navigates it programmatically.

**What RLM enables:**
- Process datasets far beyond any context window
- Cross-document reasoning without retrieval guesswork  
- Parallel delegation to sub-LLMs via `llm_batch()`
- Accumulated findings across steps via working memory
- The model decides what to look at, in what order, at what depth

### Side-by-Side Comparison

| Factor | RAG | RLM |
|---|---|---|
| Dataset location | Vector index | Python variable in REPL |
| LLM role | Passive recipient | Active reasoner |
| Search strategy | Fixed (retriever decides) | Dynamic (LLM decides) |
| Cross-doc reasoning | Weak | Strong |
| Context window limit | Hard constraint | Bypassed via code execution |
| Parallelism | No | Yes — via sub-LLM dispatch |
| Hallucination source | Gaps in retrieved chunks | Deeper recursion / overthinking |

---

## Project Workflow

```
Topic: "retrieval augmented generation"
          │
          ▼
┌─────────────────────┐
│   fetch_papers.py   │  ← ArXiv API → list of paper dicts
└─────────┬───────────┘
          │  papers = [{id, title, authors, abstract, year, url}, ...]
          ▼
┌─────────────────────┐
│   environment.py    │  ← papers stored in Python namespace
│                     │     functions registered: search_abstracts,
│   ReplEnvironment   │     get_paper, write_memory, read_memory,
│                     │     llm_batch, FINAL
└─────────┬───────────┘
          │  env.get_env_state() → sent to LLM each step
          ▼
┌──────────────────────────────────────────────┐
│              synthesizer.py                  │
│                                              │
│  for step in range(MAX_STEPS):               │
│      prompt = env_state + history + task     │
│      code   = llm_call(prompt)  ← Main LLM  │
│      output = env.execute(code)              │
│      history.append({code, output})          │
│      if env.final_answer: break              │
└──────────┬───────────────────────────────────┘
           │
           │  Step 1: llm_batch([abstract prompts × N papers])
           │          ↓ parallel sub-LLM calls via ThreadPoolExecutor
           │          ↓ each sub-LLM sees only its paper
           │          ↓ summaries returned as list
           │          write_memory('summaries', combined)
           │
           │  Step 2: llm_batch([themes + contradictions prompt])
           │          write_memory('themes', result)
           │
           │  Step 3: llm_batch([open questions prompt])
           │          write_memory('questions', result)
           │
           │  Step 4: read all memory → compile review → FINAL()
           ▼
┌─────────────────────────────────┐
│       LITERATURE REVIEW         │
│  ─────────────────────────────  │
│  OVERVIEW                       │
│  KEY THEMES                     │
│  KEY FINDINGS                   │
│  CONTRADICTIONS                 │
│  OPEN QUESTIONS                 │
│  CITATIONS                      │
└─────────────────────────────────┘
```

---

## Parallelism: How `llm_batch()` Works

When the main LLM needs to summarize 15 papers, it calls `llm_batch()` with a list of 15 prompts. Without parallelism, this would be sequential — send prompt, wait ~3s, send next prompt, wait — roughly 45 seconds total.

`llm_batch()` uses Python's `ThreadPoolExecutor` to fire all API calls simultaneously:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def llm_batch(prompts: list[str]) -> list[str]:
    results = [None] * len(prompts)

    def call_single(index, prompt):
        time.sleep(index * 2)      # stagger to avoid TPM rate limits
        return index, llm_call(prompt)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(call_single, i, p): i
                   for i, p in enumerate(prompts)}
        for future in as_completed(futures):
            index, response = future.result()
            results[index] = response

    return results   # ordered list — matches input prompt order
```

Each thread is independent. Sub-LLM 1 doesn't know sub-LLM 7 exists. They each receive only their assigned prompt — no namespace access, no shared state. Results are collected by index so the output list stays ordered even though threads complete out of order.

This brings ~60% faster turnaround compared to sequential processing on 15+ papers.

---

## REPL Environment

The environment is the core of the RLM pattern. Papers are stored in a Python `namespace` dict — the same mechanism Python uses for variable scope.

```python
self.namespace = {
    "papers":           papers,              # full dataset — never in prompt
    "search_abstracts": self._search_abstracts,
    "get_paper":        self._get_paper,
    "write_memory":     self._write_memory,
    "read_memory":      self._read_memory,
    "llm_batch":        self._llm_batch,
    "FINAL":            self._final,
    "re": re, "json": json, "len": len,      # stdlib the LLM might need
    ...
}
```

When the LLM writes `papers[0]['abstract']`, the `execute()` method runs it:

```python
def execute(self, code: str) -> str:
    stdout_capture = io.StringIO()
    with redirect_stdout(stdout_capture):
        exec(code, self.namespace)           # runs inside namespace
    return stdout_capture.getvalue()         # captured print output → back to LLM
```

The LLM operates on data without ever holding it in context. `exec()` is the bridge between LLM-generated code and real Python execution.

**Working memory** is a separate key-value store the LLM accumulates findings into across steps — `write_memory('summaries', text)` / `read_memory('summaries')`. This is how knowledge persists across the reasoning loop without bloating the main context.

---

## File Structure

```
arxiv-rlm/
├── fetch_papers.py      # ArXiv API wrapper → returns list of paper dicts
├── environment.py       # ReplEnvironment class — namespace, exec(), memory, functions
├── llm.py               # llm_call(), parse_code(), llm_batch()
├── synthesizer.py       # reasoning loop — observe → decide → execute → repeat
├── test_phase1.py       # standalone environment tests (no LLM)
├── .env                 # GROQ_API_KEY (not committed)
└── README.md
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| LLM Provider | Groq API |
| Model | `llama-3.3-70b-versatile` |
| Paper Source | ArXiv via `arxiv` Python library |
| Parallelism | `concurrent.futures.ThreadPoolExecutor` |
| REPL Execution | Python built-in `exec()` |
| Environment | `python-dotenv` + `venv` |
| Frameworks | **None** |

---

## Setup

**1. Clone and create virtual environment**
```bash
git clone https://github.com/yourusername/arxiv-rlm
cd arxiv-rlm
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

**2. Install dependencies**
```bash
pip install arxiv groq python-dotenv
```

**3. Add API key**

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com)

---

## Run

```bash
python synthesizer.py
```

To change topic or paper count, edit the bottom of `synthesizer.py`:

```python
run_synthesis(
    topic="retrieval augmented generation",
    max_papers=5        # keep at 5 on Groq free tier
)
```

**Note on rate limits:** Groq's free tier has token-per-minute limits. Keep `max_papers` at 5 unless you're on a paid tier. The `llm_batch()` stagger delay handles per-minute limits; the daily cap (100K tokens) is the harder constraint.

---

## Example Output

```
OVERVIEW
These 5 papers span 2023-2025 and collectively address the challenge of improving
retrieval quality, generation faithfulness, and scalability in RAG systems...

KEY THEMES
1. Active vs Passive Retrieval: Several papers challenge the assumption that retrieval
   should happen once before generation...

KEY FINDINGS
- DuetRAG (2024): Combines domain fine-tuned model with RAG model collaboratively...
- FLARE (2023): Introduces iterative retrieval triggered by model uncertainty...

CONTRADICTIONS
Centralized vs Decentralized architectures represent a core tension — DuetRAG assumes
a centralized knowledge base while DRAG proposes peer-to-peer retrieval...

OPEN QUESTIONS
1. How can retrieval-augmented systems handle dynamic, continuously updated knowledge
   bases without full re-indexing?...

CITATIONS
DuetRAG: Collaborative Retrieval-Augmented Generation (2024) - https://arxiv.org/abs/2405.13002v1
Active Retrieval Augmented Generation (2023) - https://arxiv.org/abs/2305.06983v2
...
```

---

## Limitations

- **Groq free tier:** 100K tokens/day. Run with `max_papers=5` to stay within limits
- **Sub-LLMs are stateless:** They have no namespace access — you must include all needed data in the prompt string explicitly
- **Recursion depth is 1:** Sub-LLMs don't spawn their own sub-LLMs. Deeper recursion would require giving sub-LLMs their own REPL instances
- **Search quality:** ArXiv query results depend on keyword matching — off-topic papers can appear for broad queries

---

<div align="center">
Built with Python · No frameworks · From scratch
</div>
