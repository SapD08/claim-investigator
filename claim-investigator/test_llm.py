"""Check that the LLM API works, with one tiny request.

Usage: LLM_API_KEY=<your-key> python test_llm.py
"""
import os
import sys

from investigator.config import LLM_BASE_URL, STRONG_MODEL
from investigator.llm import LLM


def main():
    if not os.getenv("LLM_API_KEY"):
        sys.exit("LLM_API_KEY is not set. Run: LLM_API_KEY=<your-key> python test_llm.py")
    print(f"Model: {STRONG_MODEL}  API: {LLM_BASE_URL}")
    reply = LLM(STRONG_MODEL).ask("You are a helpful assistant.", "Say hello in one word.")
    print(reply.text)
    print(f"{reply.input_tokens} in, {reply.output_tokens} out, {reply.seconds:.1f}s")


if __name__ == "__main__":
    main()
