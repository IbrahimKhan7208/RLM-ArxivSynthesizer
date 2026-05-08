from groq import Groq
from dotenv import load_dotenv
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MAIN_MODEL = "openai/gpt-oss-120b"

def llm_call(prompt: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=MAIN_MODEL,
        messages=messages,
        max_tokens=1000,
        temperature=0.0
    )
    return response.choices[0].message.content

def parse_code(response: str) -> str:
    if "```python" in response:
        return response.split("```python")[1].split("```")[0].strip()
    elif "```" in response:
        return response.split("```")[1].split("```")[0].strip()
    return response.strip()

def llm_batch(prompts: list[str], system: str = "") -> list[str]:
    results = [None] * len(prompts)

    def call_single(index: int, prompt: str) -> tuple[int, str]:
        time.sleep(index * 2)  # stagger requests to avoid hitting TPM limit
        response = llm_call(prompt, system=system)
        return index, response

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(call_single, i, p): i for i, p in enumerate(prompts)}
        for future in as_completed(futures):
            index, response = future.result()
            results[index] = response
            print(f"  [sub-LLM {index + 1}/{len(prompts)} done]")

    time.sleep(5)  # pause after each batch
    return results