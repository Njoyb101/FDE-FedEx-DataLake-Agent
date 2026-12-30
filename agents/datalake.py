from pprint import pprint
from typing import Literal

from IPython.display import Image
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from schemas.agents import DataLakeDevAgent_Schema
from tools.datalake import DataLakeToolkit
from utils.awsdatalake import AWSDataLake
from utils.graph_utils import Node, Route
from utils.llm import PickLlm


class DataLakeDevAgent:
    """LangGraph-powered AWS Data Lake Developer Agent."""

    SYSTEM_PROMPT = (
        "You're an AWS Data Lake Developer Agent with access to tools to interact with the "
        "AWS Data Lake, including uploading, downloading, copying, moving, and deleting files, "
        "as well as managing buckets and directories."
        "You can take actions using these tools based on the user's requests and the current state "
        "of the data lake. For multi-step workflows, plan and execute steps sequentially "
        "(for example, creating a missing folder before retrying an upload). "
        "Always consider the current state of the data lake and available tools when formulating actions."
    )

    def __init__(
        self,
        datalake_client: AWSDataLake | None = None,
        llm: BaseChatModel | None = None,
        verbose: bool = True,
    ):
        self.verbose = verbose
        self.toolkit = DataLakeToolkit(datalake_client=datalake_client)

        base_llm = llm or PickLlm().get_llm()
        self.llm_with_tools = base_llm.bind_tools(self.toolkit.tools)

        self.graph: CompiledStateGraph = self._build_graph()

    def _llm_node(self, state: DataLakeDevAgent_Schema) -> DataLakeDevAgent_Schema:
        messages = [SystemMessage(content=self.SYSTEM_PROMPT), *state.messages]
        response = self.llm_with_tools.invoke(messages)
        return {"messages": state.messages + [response]}

    def _tool_node(self, state: DataLakeDevAgent_Schema) -> DataLakeDevAgent_Schema:
        last_message = state.messages[-1]
        tool_results: list[ToolMessage] = []

        for tool_call in last_message.tool_calls:
            tool_fn = self.toolkit.tools_by_name[tool_call["name"]]
            observation = tool_fn.invoke(tool_call["args"])

            tool_message = ToolMessage(
                content=str(observation),
                tool_call_id=tool_call["id"],
            )
            if self.verbose:
                pprint(tool_message)

            tool_results.append(tool_message)

        return {"messages": state.messages + tool_results}

    @staticmethod
    def _should_continue(state: DataLakeDevAgent_Schema) -> Literal[Route.TOOL, Route.END]:
        last_message = state.messages[-1]
        if getattr(last_message, "tool_calls", None):
            return Route.TOOL
        return Route.END

    def _build_graph(self) -> None:
        self.workflow = StateGraph(DataLakeDevAgent_Schema)

        self.workflow.add_node(Node.LLM, self._llm_node)
        self.workflow.add_node(Node.TOOL, self._tool_node)

        self.workflow.add_edge(START, Node.LLM)
        self.workflow.add_conditional_edges(
            Node.LLM,
            self._should_continue,
            {Route.TOOL: Node.TOOL, Route.END: END},
        )
        self.workflow.add_edge(Node.TOOL, Node.LLM)

        return self.workflow.compile()
        

    def save_graph_image(self, output_path: str = "images/datalake_agent_graph.png") -> None:
        """Render the compiled LangGraph workflow as a Mermaid PNG and save it to disk."""
        img = Image(self.graph.get_graph().draw_mermaid_png())
        with open(output_path, "wb") as f:
            f.write(img.data)

    def run(self, query: str, save_output_path: str | None = None) -> None:
        """Execute the agent with a user prompt and optionally save the response to a file."""
        initial_state = {"messages": [HumanMessage(content=query)]}
        self.last_response = self.graph.invoke(initial_state)
        if self.verbose:
            print(self.last_response)
        if save_output_path:
            with open(save_output_path, "w", encoding="utf-8") as f:
                f.write(str(self.last_response))


if __name__ == "__main__":
    LOCAL_S3_BUCKET = "fde-fedex-agent"
    agent = DataLakeDevAgent(verbose=True)
    agent.save_graph_image("images/datalake_agent_graph.png")
    print("Image Created...")
    # query = f"""
    #     I want to upload data to the data lake to the bucket - {LOCAL_S3_BUCKET}.
    #     I want to upload a csv file which is located at 'data/products.csv'
    #     Please create a folder as well called clouddatalake and upload this file
    #     into that folder.
    # """
    # query = f"""
    #     I want to download the data from the data lake, specifically from the bucket - {LOCAL_S3_BUCKET}.
    #     I want to download all the files which are inside clouddatalake folder.
    #     Please save the files inside the local path - "data/downloads"
    # """
    # query = f"""
    #     I want to move all the files from my datalake - {LOCAL_S3_BUCKET} and folder 'clouddatalake' to another location.
    #     Please move them to the same bucket but create a new folder called 'moved_files' and place all the files there.
    # """
    # query = f"""
    # I want to move all the files from my datalake - {LOCAL_S3_BUCKET} and folder 'clouddatalake' to another location.
    # Please move them to the same bucket but create a new folder called 'moved_files_new' and place all the files there.
    # """
    # agent.run(query=query, save_output_path="datalake_agent_response.txt")
