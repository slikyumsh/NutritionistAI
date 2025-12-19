from langchain_openai import ChatOpenAI
from .config import BASE_URL, API_KEY, MODEL_NAME, LLM_TEMPERATURE, HTTP_RETRIES, HTTP_TIMEOUT

def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=LLM_TEMPERATURE,
        max_retries=3,
        timeout=240,
    )
