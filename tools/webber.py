from langchain_core.tools import BaseTool, tool

from utils.web_utils import fetch_web_content_tavily

# Define a recursive type alias for valid JSON arguments (Python 3.12+)
type ToolArgs = dict[str, object]


class WebberTools:
    """Encapsulates all tools and tool execution logic for the Webber Agent."""

    def __init__(self) -> None:
        self.tools: list[BaseTool] = [self._create_search_tool()]
        self.tools_by_name: dict[str, BaseTool] = {
            t.name: t for t in self.tools
        }

    @staticmethod
    def _create_search_tool() -> BaseTool:
        @tool
        def search_tool(query: str) -> str:
            """Takes a query to search in the internet and returns a string"""
            return fetch_web_content_tavily(query)

        return search_tool

    def get_tools(self) -> list[BaseTool]:
        """Returns the list of tools to be bound to the LLM."""
        return self.tools

    def execute_tool(self, tool_name: str, tool_args: ToolArgs) -> object:
        """Executes a specific tool by name with the provided arguments."""
        tool_instance = self.tools_by_name[tool_name]
        return tool_instance.invoke(tool_args)
