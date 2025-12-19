import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))

BASE_URL = os.getenv("LITELLM_BASE_URL", "http://a6k2.dgx:34000/v1")
API_KEY = os.getenv("LITELLM_API_KEY", "") or "dummy_key"
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-32b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

HTTP_TIMEOUT = float(os.getenv("HTTP_TIMEOUT", "60"))
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "3"))

USER_ID = os.getenv("USER_ID", "me")
