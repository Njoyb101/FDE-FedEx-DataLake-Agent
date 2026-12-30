from agents.base_agent import BaseToolAgent
from schemas.agents import WebberAgentSchema
from tools.webber import WebberTools


class WebberAgent(BaseToolAgent[WebberAgentSchema, WebberTools]):
    SYSTEM_PROMPT = (
        "Answer the following question based on the conversations. "
        "answer in less than 20 words. Use the tools in all cases"
    )
    state_schema = WebberAgentSchema

    def __init__(self, toolkit: WebberTools | None = None, **kwargs) -> None:
        super().__init__(toolkit=toolkit or WebberTools(), **kwargs)


if __name__ == "__main__":
    agent = WebberAgent()
    agent.save_graph_image("./images/webber_agent_graph.png")

    query = "What is the latest News on Oracle ?"
    response = agent.run(query)
    print(response)
