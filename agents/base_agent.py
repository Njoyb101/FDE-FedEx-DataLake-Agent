from abc import ABC, abstractmethod
from pprint import pprint
from typing import Any

from IPython.display import Image
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from utils.graph_utils import Node, Route
from utils.llm import PickLlm


# Declare type parameters inline right after the class name
class BaseToolAgent[StateT, ToolkitT](ABC):
    """Abstract base class for standard ReAct (LLM + Tool) LangGraph agents."""

    SYSTEM_PROMPT: str = ""

    @property
    @abstractmethod
    def state_schema(self) -> type[StateT]:
        """The Pydantic or TypedDict state schema for the graph."""
        ...

    def __init__(
        self,
        toolkit: ToolkitT,
        llm: BaseChatModel | None = None,
        verbose: bool = False,
    ) -> None:
        self.toolkit = toolkit
        self.verbose = verbose

        base_llm = llm or PickLlm().get_llm()
        self.llm_with_tools = base_llm.bind_tools(self._get_tools())
        self.graph: CompiledStateGraph = self._build_graph()

    # --- Hook Methods (Override only when a toolkit/prompt differs) ---

    def _get_tools(self) -> list[Any]:
        """Standardizes toolkit access across .tools and .get_tools()."""
        if hasattr(self.toolkit, "get_tools"):
            return self.toolkit.get_tools()
        return self.toolkit.tools

    def _execute_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Standardizes tool execution across .execute_tool() and .tools_by_name."""
        if hasattr(self.toolkit, "execute_tool"):
            return self.toolkit.execute_tool(tool_name=tool_name, tool_args=tool_args)
        return self.toolkit.tools_by_name[tool_name].invoke(tool_args)

    def _build_prompt(self, state: StateT) -> list[BaseMessage] | str:
        """Default message list prompt; override if using custom string formatting."""
        return [SystemMessage(content=self.SYSTEM_PROMPT), *state.messages]

    # --- Core LangGraph Nodes & Routing ---

    def _llm_node(self, state: StateT) -> dict[str, list[BaseMessage]]:
        prompt = self._build_prompt(state)
        response = self.llm_with_tools.invoke(prompt)
        return {"messages": state.messages + [response]}

    def _tool_node(self, state: StateT) -> dict[str, list[BaseMessage]]:
        last_message = state.messages[-1]
        tool_results: list[ToolMessage] = []

        for tool_call in last_message.tool_calls:
            observation = self._execute_tool(tool_call["name"], tool_call["args"])
            tool_message = ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"],
            )
            if self.verbose:
                pprint(tool_message)
            tool_results.append(tool_message)

        return {"messages": state.messages + tool_results}

    @staticmethod
    def _is_tool_call(state: StateT) -> Route:
        last_message = state.messages[-1]
        if getattr(last_message, "tool_calls", None):
            return Route.TOOL
        return Route.END

    def _build_graph(self) -> CompiledStateGraph:
        workflow = StateGraph(self.state_schema)

        workflow.add_node(Node.LLM, self._llm_node)
        workflow.add_node(Node.TOOL, self._tool_node)

        workflow.add_edge(START, Node.LLM)
        workflow.add_conditional_edges(
            Node.LLM,
            self._is_tool_call,
            {
                Route.TOOL: Node.TOOL,
                Route.END: END,
            },
        )
        workflow.add_edge(Node.TOOL, Node.LLM)

        return workflow.compile()

    # --- Public Utilities ---

    def save_graph_image(self, output_path: str) -> None:
        img = Image(self.graph.get_graph().draw_mermaid_png())
        with open(output_path, "wb") as f:
            f.write(img.data)

    def run(self, query: str, save_output_path: str | None = None) -> dict[str, Any]:
        initial_state = {"messages": [HumanMessage(content=query)]}
        result = self.graph.invoke(initial_state)

        if self.verbose:
            print(result)
        if save_output_path:
            with open(save_output_path, "w", encoding="utf-8") as f:
                f.write(str(result))

        return result

    # Alias so existing calls to AnalystAgent.invoke() don't break
    invoke = run
