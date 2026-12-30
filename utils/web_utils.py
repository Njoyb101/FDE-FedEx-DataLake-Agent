from langchain_community.tools import DuckDuckGoSearchResults
from langchain_tavily import TavilySearch

from utils.env_loader import get_tavily_api_key


def fetch_web_content_ddg(query: str) -> str:
    search = DuckDuckGoSearchResults()
    return search.invoke(query)


def fetch_web_content_tavily(query: str) -> str:
    search = TavilySearch(
        tavily_api_key= get_tavily_api_key(),
        max_results=1,
        topic="general",
        include_answer=False,
        include_raw_content=False,
        include_images=False,
        include_image_descriptions=False,
        search_depth="basic",
        time_range="day",
        include_domains=None,
        exclude_domains=None,
        country=None,
        include_favicon=False,
        include_usage=False,
    )
    # return search.invoke({"query": query})["results"][0]["title"]
    return search.invoke({"query": query})["results"][0]


if __name__ == "__main__":
    query = "What is the capital of India?"
    print(fetch_web_content_ddg(query))
    print("============================================")

    tavily_response = fetch_web_content_tavily(query)
    print(tavily_response["results"][0]["title"])
