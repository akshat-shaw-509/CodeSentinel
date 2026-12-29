from langchain_openai import OpenAIEmbeddings

from app.config import config


def get_embedding_model():
    return OpenAIEmbeddings(
        api_key=config.OPENAI_API_KEY or None,
        base_url=config.OPENAI_BASE_URL or None,
        model=config.OPENAI_EMBEDDING_MODEL,
        # Send raw strings so OpenAI-compatible providers like OpenRouter accept the request.
        check_embedding_ctx_length=False,
    )
