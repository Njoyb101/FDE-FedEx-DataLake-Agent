import os

from dotenv import load_dotenv


def get_api_key_base_url():

    load_dotenv(override=True)
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    if not openrouter_api_key:
        raise ValueError(
            "No OpenRouter API key found. Add OPENROUTER_API_KEY to the .env file"
        )

    return openrouter_api_key, OPENROUTER_BASE_URL
