import os

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault(
    "USER_AGENT",
    "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36",
)

TXT_FILE_PATH = "txt/test.txt"
PDF_FILE_PATH = "pdf/test.pdf"
