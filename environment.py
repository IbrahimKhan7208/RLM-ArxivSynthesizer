import io
import re
import json
from contextlib import redirect_stdout, redirect_stderr
from llm import llm_batch as _llm_batch_fn


class ReplEnvironment:
    """
    The REPL environment for the ArXiv RLM project.
    
    Papers are stored as a Python variable in namespace —
    NOT passed into any LLM prompt. The LLM will later
    write code that runs here via execute().
    """

    def __init__(self, papers: list[dict], max_output_chars: int = 5000):
        self.final_answer = None
        self.max_output_chars = max_output_chars
        self.sub_call_count = 0
        self.call_log = []  # every execute() call recorded here

        # This is the core of RLM — data lives in namespace, not in prompt
        self.namespace = {
            # Your dataset — the LLM will access this by writing code
            "papers": papers,

            # Helper functions the LLM can call
            "search_abstracts": self._search_abstracts,
            "get_paper": self._get_paper,
            "write_memory": self._write_memory,
            "read_memory": self._read_memory,
            "llm_batch": self._llm_batch,
            "FINAL": self._final,

            # Standard Python the LLM might need
            "re": re,
            "json": json,
            "len": len,
            "print": print,
            "str": str,
            "list": list,
            "dict": dict,
            "range": range,
            "enumerate": enumerate,
            "sorted": sorted,
            "sum": sum,
            "set": set,
            "zip": zip,
            "isinstance": isinstance,
            "True": True,
            "False": False,
            "None": None,
        }

        # Separate working memory — LLM accumulates findings here
        self._memory = {}

    # ── Functions the LLM can call ──────────────────────────────

    def _search_abstracts(self, query: str) -> list[dict]:
        """
        Simple keyword search across paper abstracts.
        Returns list of {id, title, snippet} for matching papers.
        """
        query_lower = query.lower()
        results = []
        for paper in self.namespace["papers"]:
            if query_lower in paper["abstract"].lower() or \
               query_lower in paper["title"].lower():
                results.append({
                    "id": paper["id"],
                    "title": paper["title"],
                    "snippet": paper["abstract"][:200]
                })
        return results

    def _get_paper(self, paper_id: str) -> dict:
        """
        Retrieve a single paper by its ID.
        """
        for paper in self.namespace["papers"]:
            if paper["id"] == paper_id:
                return paper
        return {"error": f"Paper {paper_id} not found"}

    def _write_memory(self, key: str, value: str):
        """
        Store a finding. LLM uses this to accumulate knowledge
        across multiple reasoning steps.
        """
        self._memory[key] = value
        print(f"[memory written: {key}]")

    def _read_memory(self, key: str) -> str:
        """
        Read a previously stored finding.
        """
        return self._memory.get(key, f"[no memory found for key: {key}]")
    
    def _llm_batch(self, prompts: list[str]) -> list[str]:
        """
        Dispatch multiple prompts to sub-LLMs in parallel.
        Returns list of string responses — results never enter main context directly.
        """
        self.sub_call_count += len(prompts)
        print(f"[llm_batch: firing {len(prompts)} sub-LLM calls]")
        return _llm_batch_fn(prompts)

    def _final(self, answer: str):
        """
        LLM calls this to submit its final answer and stop the loop.
        """
        self.final_answer = str(answer)
        print(f"[FINAL ANSWER SUBMITTED]")

    # ── The execution engine ─────────────────────────────────────

    def execute(self, code: str) -> str:
        """
        Run LLM-generated Python code inside the namespace.
        Returns whatever was printed — this goes back to the LLM.
        """
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        self.call_log.append({"code": code})

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(code, self.namespace)
            output = stdout_capture.getvalue()
        except Exception as e:
            output = f"ERROR: {type(e).__name__}: {e}"

        # Truncate so LLM isn't overwhelmed
        if len(output) > self.max_output_chars:
            output = output[:self.max_output_chars] + \
                     f"\n... [truncated to {self.max_output_chars} chars]"

        return output

    def get_env_state(self) -> str:
        paper_list = "\n".join([
            f"  [{i}] id={p['id']} | {p['year']} | {p['title'][:60]}"
            for i, p in enumerate(self.namespace["papers"])
        ])

        return f"""ENVIRONMENT STATE
=================
Total papers loaded: {len(self.namespace['papers'])}
Memory keys stored: {list(self._memory.keys())}
Actions taken so far: {len(self.call_log)}

AVAILABLE FUNCTIONS
===================
- search_abstracts(query: str) -> list of matching papers with snippets
- get_paper(paper_id: str) -> full paper dict
- write_memory(key: str, value: str) -> store a finding
- read_memory(key: str) -> retrieve a finding
- llm_batch(prompts: list[str]) -> list of responses, runs in parallel
- FINAL(answer: str) -> submit your final answer and stop

PAPERS LOADED
=============
{paper_list}

Write Python code to operate on this environment.
"""