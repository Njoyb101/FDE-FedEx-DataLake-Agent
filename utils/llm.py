from langchain_openai import ChatOpenAI

from utils.env_loader import get_openrouter_api_key_base_url

openrouter_api_key, OPENROUTER_BASE_URL = get_openrouter_api_key_base_url()


class PickLlm:
    def __init__(self):
        pass

    def get_llm(self):
        llm = ChatOpenAI(
            model="openrouter/free",
            base_url=OPENROUTER_BASE_URL,
            api_key=openrouter_api_key,
        )
        return llm


if __name__ == "__main__":
    myobj = PickLlm()
    llm_instance = myobj.get_llm()
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant who answers in the most simplest way possible.",
        },
        {"role": "user", "content": "What is the meaning of the life?"},
    ]

    response = llm_instance.invoke(messages)
    print(type(response))
    print(response.model_dump_json(indent=2))
