from pprint import pprint

from IPython.display import Image
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from schemas.agents import InsightsAnalystAgent_Schema
from tools.analyst import AnalystToolKit
from utils.graph_utils import Node, Route
from utils.llm import PickLlm


class AnalystAgent:
    """Encapsulates the LLM setup, LangGraph nodes, routing logic, and graph compilation."""

    def __init__(self, toolkit: AnalystToolKit):
        self.toolkit = toolkit
        self.tools = self.toolkit.tools
        self.tools_by_name = self.toolkit.tools_by_name

        # Initialize and bind LLM
        pick_llm = PickLlm()
        llm = pick_llm.get_llm()
        self.llm_bind = llm.bind_tools(self.tools)

        # Build and compile the state graph
        self.graph = self._build_graph()

    def llm_node(self, state: InsightsAnalystAgent_Schema) -> InsightsAnalystAgent_Schema:
        messages = state.messages

        prompt = f"""
            You are an insights analyst which provides insights as per the user request. You also have access to 
            the files stored in the 'uploads' directory for analysis. The 'uploads' directory location is relative to the current working directory
            which is :

            root
            |
            |-- uploads
                |-- <files in uploads directory>
            |-- agents (cwd)
            |-- main.py
            |
            |
            You can use Pandas or Python code to process and analyze the data as needed.
            You can use run_python_code tool to execute Python code for your analysis.

            Here's the message history you have received so far:
            {messages!s}
        """ 

        response = self.llm_bind.invoke(prompt)
        state.messages = messages + [response]
        return state

    def tool_node(self, state: InsightsAnalystAgent_Schema) -> InsightsAnalystAgent_Schema:
        messages_input = state.messages  # Pydantic model
        tool_results = []
        tool_calls = state.messages[-1].tool_calls

        for tool_call in tool_calls:
            selected_tool = self.tools_by_name[tool_call["name"]]
            observation = selected_tool.invoke(tool_call["args"])

            tool_message = ToolMessage(content=observation, tool_call_id=tool_call["id"])
            pprint(tool_message)
            tool_results.append(tool_message)

        state.messages = messages_input + tool_results
        return state

    def is_tool_call(self, state: InsightsAnalystAgent_Schema) -> str:
        tool_calls = state.messages[-1].tool_calls
        return Route.TOOL  if tool_calls else Route.END

    def _build_graph(self):
        workflow = StateGraph(InsightsAnalystAgent_Schema)
        
        workflow.add_node(Node.LLM, self.llm_node)
        workflow.add_node(Node.TOOL, self.tool_node)

        workflow.add_edge(START, Node.LLM)
        workflow.add_conditional_edges(
            Node.LLM,
            self.is_tool_call,
            {
                Route.TOOL: Node.TOOL,
                Route.END: END,
            },
        )
        workflow.add_edge(Node.TOOL, Node.LLM)

        return workflow.compile()

    def save_graph_image(self, output_path: str = "images/analyst_agent_graph.png"):
        img = Image(self.graph.get_graph().draw_mermaid_png())
        with open(output_path, "wb") as f:
            f.write(img.data)

    def invoke(self, query: str):
        return self.graph.invoke({"messages": [HumanMessage(content=query)]})




if __name__ == "__main__":
    toolkit = AnalystToolKit()
    agent = AnalystAgent(toolkit=toolkit)

    agent.save_graph_image("images/analyst_agent_graph.png")

    query = "I want to analyze how many products do we have in each category."
    response = agent.invoke(query)

    msg = response["messages"][-1]
    content = msg.content if hasattr(msg, "content") else msg["content"]

    # If content is a list of blocks (e.g., multimodal/Anthropic/Gemini parts), join text parts
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", str(part))
            for part in content
        )

    with open("./sample_results/analyst_agent_response.md", "w", encoding="utf-8") as f:
        f.write(str(content))

    print("response is written successfully...")