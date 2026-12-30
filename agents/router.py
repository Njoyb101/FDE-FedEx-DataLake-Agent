from pathlib import Path
from typing import ClassVar

from IPython.display import Image
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from agents.analyst import AnalystAgent
from agents.base_agent import BaseToolAgent
from agents.datalake import DataLakeDevAgent
from agents.webber import WebberAgent
from schemas.agents import MainAgent_Schema
from utils.graph_utils import Node, Route
from utils.llm import PickLlm


class AgentRouter:
    """Handles LLM-based routing decisions to select the appropriate sub-agent."""
    VALID_ROUTES: ClassVar[set[Route]] = {Route.DATALAKE, Route.ANALYST, Route.WEB}


    def __init__(self) -> None:
        self.llm = PickLlm().get_llm()

    def _build_prompt(self, messages) -> str:
        return f"""
            You are a router. Route the incoming request to the right agent:
            - "{Route.DATALAKE}": Handles data lake operations and management.
            - "{Route.ANALYST}": Handles data analysis and insights generation.
            - "{Route.WEB}": Handles web content fetching and processing.

            Output ONLY one word from: "{Route.DATALAKE}", "{Route.ANALYST}", or "{Route.WEB}".
            Do not include explanations or extra text.

            User's request: {messages[-1].content}
        """

    def route(self, state: MainAgent_Schema) -> MainAgent_Schema:
        prompt = self._build_prompt(state.messages)
        raw_response = self.llm.invoke(prompt).content.strip().lower().strip("\"'")

        state.route = Route(raw_response) if raw_response in self.VALID_ROUTES else Route.WEB
        print(f"Routing decision: {state.route}")
        return state

    @staticmethod
    def decide_next_node(state: MainAgent_Schema) -> Route:
        return Route(state.route)


class SubAgentNode:
    """Reusable callable node wrapper for invoking BaseToolAgent sub-agents."""

    # Typed directly against your new BaseToolAgent!
    def __init__(self, name: str, agent: BaseToolAgent) -> None:
        self.name = name
        self.agent = agent

    def __call__(self, state: MainAgent_Schema) -> MainAgent_Schema:
        query = state.messages[-1].content
        print(f"{self.name} agent received query: {query}")

        result = self.agent.run(query)
        final_ai_message = result["messages"][-1]

        state.messages = state.messages + [final_ai_message]
        return state


class MainAgentOrchestrator:
    """Builds and executes the main LangGraph workflow."""

    def __init__(
        self,
        webber_agent: BaseToolAgent | None = None,
        datalake_agent: BaseToolAgent | None = None,
        analyst_agent: BaseToolAgent | None = None,
    ) -> None:
        self.router = AgentRouter()

        # Fixed: Instantiate the agents instead of passing class references
        self.webber_node = SubAgentNode("Webber", webber_agent or WebberAgent())
        self.datalake_node = SubAgentNode("Datalake", datalake_agent or DataLakeDevAgent())
        self.analyst_node = SubAgentNode("InsightsAnalyst", analyst_agent or AnalystAgent())

        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(MainAgent_Schema)

        # Nodes
        workflow.add_node(Node.ROUTER, self.router.route)
        workflow.add_node(Node.WEB, self.webber_node)
        workflow.add_node(Node.DATALAKE, self.datalake_node)
        workflow.add_node(Node.ANALYST, self.analyst_node)

        # Edges
        workflow.add_edge(START, Node.ROUTER)
        workflow.add_conditional_edges(
            Node.ROUTER,
            self.router.decide_next_node,
            {
                Route.WEB: Node.WEB,
                Route.DATALAKE: Node.DATALAKE,
                Route.ANALYST: Node.ANALYST,
            },
        )
        workflow.add_edge(Node.WEB, END)
        workflow.add_edge(Node.DATALAKE, END)
        workflow.add_edge(Node.ANALYST, END)

        return workflow.compile()

    def run(self, query: str) -> dict:
        initial_state = MainAgent_Schema(
            messages=[HumanMessage(content=query)],
            route=Route.WEB,  # Safe default to WEB
        )
        return self.graph.invoke(initial_state)

    def save_graph_image(self, filename: str = "images/main_agent_graph.png") -> None:
        img = Image(self.graph.get_graph().draw_mermaid_png())
        with open(filename, "wb") as f:
            f.write(img.data)


if __name__ == "__main__":
    orchestrator = MainAgentOrchestrator()
    # orchestrator.save_graph_image()

    query = input("Enter your query: ")
    response = orchestrator.run(query)

    # Print just the final agent's reply cleanly
    final_answer = response["messages"][-1].content
    print(f"\nFinal Answer:\n{final_answer}")

    # Ensure output folder exists before writing full trace
    output_file = Path("sample_results/main_agent_response.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(str(response), encoding="utf-8")