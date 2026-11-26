import os

import dotenv
from groq import Groq

# Load environment variables from .env (if the file exists)
dotenv.load_dotenv()

MODEL = "openai/gpt-oss-20b"

_client = None


def get_client() -> Groq:
    """Create the Groq client on first use.

    The key is checked here, not at import time, so importing this module
    (for tests, tooling or other scripts) never fails when no key is set.
    """
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing! Check your .env file.")
        _client = Groq(api_key=api_key)
    return _client


def generate_answer(prompt: str, system_prompt: str | None = None) -> str:
    """
    Generate an answer using Groq LLM.

    Args:
        prompt: User input prompt.
        system_prompt: Optional instructions placed before the user prompt.

    Returns:
        Generated response text.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.7,
        max_completion_tokens=1024,
    )

    return response.choices[0].message.content
