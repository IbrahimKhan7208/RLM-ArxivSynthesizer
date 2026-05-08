from fetch_papers import fetch_papers
from environment import ReplEnvironment
from llm import llm_call, parse_code

SYSTEM_PROMPT = """You are an RLM research synthesis agent operating inside a Python REPL.
You have access to a set of ArXiv papers and a set of tools to analyze them.

Your goal is to produce a structured literature review.

Rules:
- Respond with ONLY a Python code block each step. No explanation outside the block.
- Use llm_batch() to process multiple papers in parallel — never summarize papers one by one in your own reasoning.
- Use write_memory() to accumulate findings across steps.
- Use read_memory() to retrieve findings in later steps.
- Only call FINAL() when you have a complete structured review ready.
- Your FINAL() answer must have these sections:
  OVERVIEW, KEY THEMES, KEY FINDINGS, CONTRADICTIONS, OPEN QUESTIONS, CITATIONS
"""

MAX_STEPS = 15

def run_synthesis(topic: str, max_papers: int = 15) -> str:
    print(f"\nFetching papers on: '{topic}'...")
    papers = fetch_papers(topic, max_results=max_papers)
    print(f"Loaded {len(papers)} papers\n")

    env = ReplEnvironment(papers)
    history = []

    task = f"""Produce a structured literature review on the topic: '{topic}'

Follow these steps exactly:

Step 1 — Summarize each paper in parallel:
prompts = [f"Summarize this abstract. Extract: (1) main contribution (2) methodology (3) key finding.\\nAbstract: {{p['abstract']}}" for p in papers]
summaries = llm_batch(prompts)
combined = '\\n\\n'.join([f"PAPER: {{papers[i]['title']}} ({{papers[i]['year']}})\\n{{summaries[i]}}" for i in range(len(papers))])
write_memory('summaries', combined)

Step 2 — Identify themes and contradictions:
text = read_memory('summaries')
result = llm_batch([f"From these paper summaries, write:\\n1. Three key themes (2-3 sentences each)\\n2. Three contradictions or tensions between papers (2-3 sentences each)\\n\\nSummaries:\\n{{text}}"])
write_memory('themes', result[0])

Step 3 — Identify open questions:
text = read_memory('summaries')
result = llm_batch([f"From these paper summaries, list 3 open research questions that remain unsolved. 2-3 sentences each.\\n\\nSummaries:\\n{{text}}"])
write_memory('questions', result[0])

Step 4 — Compile and call FINAL:
Read all memory keys and write the complete review yourself. Do not parse or split strings.
Format it exactly as:

OVERVIEW
[2-3 sentence overview of the field based on these papers]

KEY THEMES
[content from themes memory]

KEY FINDINGS
[one finding per paper, with paper title]

CONTRADICTIONS
[content from themes memory — contradictions section]

OPEN QUESTIONS
[content from questions memory]

CITATIONS
[list each paper as: Title (Year) - URL]

Then call FINAL() with this complete text.
"""

    print(f"{'='*50}")
    print(f"TASK: Literature review on '{topic}'")
    print(f"{'='*50}\n")

    for step in range(MAX_STEPS):
        print(f"--- Step {step + 1} ---")

        history_text = ""
        if history:
            history_text = "\nACTION HISTORY\n==============\n"
            for i, h in enumerate(history):
                history_text += f"Step {i+1} code:\n{h['code']}\n"
                history_text += f"Step {i+1} output:\n{h['output']}\n\n"

        prompt = f"""
{env.get_env_state()}
{history_text}
TASK: {task}

What is your next action?
"""

        raw_response = llm_call(prompt, system=SYSTEM_PROMPT)
        code = parse_code(raw_response)

        print(f"Code:\n{code}\n")

        output = env.execute(code)
        print(f"Output:\n{output}\n")

        history.append({"code": code, "output": output})

        if env.final_answer is not None:
            print(f"\n{'='*50}")
            print("FINAL LITERATURE REVIEW")
            print(f"{'='*50}")
            print(env.final_answer)
            print(f"\nTotal sub-LLM calls made: {env.sub_call_count}")
            return env.final_answer

    print(f"\n⚠️ Hit MAX_STEPS ({MAX_STEPS}) without completing review.")
    return None


if __name__ == "__main__":
    run_synthesis(
        topic="retrieval augmented generation",
        max_papers=5
    )