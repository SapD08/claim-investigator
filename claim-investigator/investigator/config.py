"""Settings in one place. Every value can be changed with an environment variable."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "/mnt/project-files"))
POLICY_DIR = DATA_DIR / "corpus" / "policies"
RULES_DIR = DATA_DIR / "corpus" / "rules"
DEV_CASES = DATA_DIR / "dataset" / "dev.jsonl"
TEST_INPUTS = DATA_DIR / "dataset" / "test-locked" / "test_inputs.jsonl"
TEST_LABELS = DATA_DIR / "dataset" / "test-locked" / "test_labels.csv"
INDEX_DIR = Path(os.getenv("INDEX_DIR", Path(__file__).parent.parent / "index"))
GOLD_CLAUSES = Path(__file__).parent.parent / "data" / "dev_gold_clauses.csv"

# Any OpenAI-compatible API works. The default is Google AI Studio's free tier.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
LLM_API_KEY = os.getenv("LLM_API_KEY", "set-in-environment")
STRONG_MODEL = os.getenv("STRONG_MODEL", "gemma-4-31b-it")
SMALL_MODEL = os.getenv("SMALL_MODEL", "gemma-4-26b-a4b-it")
# The free tier allows about 16,000 input tokens a minute, so stay a little below it.
TOKENS_PER_MINUTE = int(os.getenv("TOKENS_PER_MINUTE", "15000"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
