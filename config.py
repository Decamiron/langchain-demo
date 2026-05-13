import os

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault(
    "USER_AGENT",
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36",
)

CHAT_GPT_MODEL = "gpt-4.1-nano"
EMBEDDING_MODEL = "text-embedding-3-small"
HF_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 1024
