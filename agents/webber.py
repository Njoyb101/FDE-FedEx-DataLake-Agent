from enum import StrEnum

from IPython.display import Image
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from schemas.agents import WebberAgentSchema
from utils.llm import PickLlm
from utils.web_utils import fetch_web_content_tavily


class WebberAgent:
    """Encapsulates the LLM, tools, nodes, and LangGraph workflow for the Webber Agent."""

    class _Route(StrEnum):
        """Defines conditional routing keys scoped only to WebberAgent."""

        TOOL = "my_tool"
        END = "end"

    LLM_NODE_NAME = "llm_node"
    TOOL_NODE_NAME = "tool_node"
    SYSTEM_PROMPT = (
        "Answer the following question based on the conversations. "
        "answer in less than 20 words. Use the tools in all cases"
    )

    def __init__(self) -> None:
        # 1. Initialize Tools
        self.tools = [self._create_search_tool()]
        self.tools_by_name = {t.name: t for t in self.tools}

        # 2. Initialize LLM and bind tools
        llm_picker = PickLlm()
        llm_obj = llm_picker.get_llm()
        self.llm_with_tools = llm_obj.bind_tools(self.tools)

        # 3. Build and compile the graph
        self.graph: CompiledStateGraph = self._build_graph()

    @staticmethod
    def _create_search_tool():
        @tool
        def search_tool(query: str) -> str:
            """Takes a query to search in the internet and returns a string"""
            return fetch_web_content_tavily(query)

        return search_tool

    def _llm_node(self, state: WebberAgentSchema) -> WebberAgentSchema:
        """Invokes the LLM with the system prompt and message history."""
        prompt = [SystemMessage(content=self.SYSTEM_PROMPT), *state.messages]
        response = self.llm_with_tools.invoke(prompt) # response is AI Message

        # ai_response = response.content # .content comes from th llm response but for a toolcall content is empty
        state.messages = state.messages + [response]
        return state

    def _tool_node(self, state: WebberAgentSchema) -> WebberAgentSchema:
        """Executes tool calls requested by the last AI message."""
        last_message = state.messages[-1]
        tool_results = []

        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]

            tool_instance = self.tools_by_name[tool_name]
            tool_response = tool_instance.invoke(tool_args)

            tool_results.append(
                ToolMessage(content=tool_response, tool_call_id=tool_id)
            )

        state.messages = state.messages + tool_results
        return state

    @classmethod
    def _is_tool_call(cls, state: WebberAgentSchema) -> _Route:
        """Function for conditional edge"""
        last_message = state.messages[-1]
        if getattr(last_message, "tool_calls", None):
            return cls._Route.TOOL
        return cls._Route.END

    def _build_graph(self) -> CompiledStateGraph:
        """Constructs and compiles the LangGraph workflow."""
        workflow = StateGraph(WebberAgentSchema)

        # Add Nodes
        workflow.add_node(self.LLM_NODE_NAME, self._llm_node)
        workflow.add_node(self.TOOL_NODE_NAME, self._tool_node)

        # Add Edges
        workflow.add_edge(START, self.LLM_NODE_NAME)
        workflow.add_conditional_edges(
            self.LLM_NODE_NAME,
            self._is_tool_call,
            {
                self._Route.TOOL: self.TOOL_NODE_NAME,
                self._Route.END: END,
            },
        )
        workflow.add_edge(self.TOOL_NODE_NAME, self.LLM_NODE_NAME)

        return workflow.compile()

    def save_graph_image(self, output_path: str) -> None:
        """Saves a Mermaid PNG representation of the compiled graph."""
        img = Image(self.graph.get_graph().draw_mermaid_png())
        with open(output_path, "wb") as f:
            f.write(img.data)

    def run(self, query: str) -> dict:
        """Invokes the compiled agent with a user query."""
        # print(self.llm_with_tools.invoke(query))
        return self.graph.invoke({"messages": [HumanMessage(query)]})


if __name__ == "__main__":
    agent = WebberAgent()
    agent.save_graph_image("./images/webber_agent_graph.png")

    query = "What is the latest News on Oracle ?"
    response = agent.run(query)
    print(response)
