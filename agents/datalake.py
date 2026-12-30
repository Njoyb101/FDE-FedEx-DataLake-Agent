from langchain_core.language_models.chat_models import BaseChatModel

from agents.base_agent import BaseToolAgent
from schemas.agents import DataLakeDevAgent_Schema
from tools.datalake import DataLakeToolkit
from utils.awsdatalake import AWSDataLake


class DataLakeDevAgent(BaseToolAgent[DataLakeDevAgent_Schema, DataLakeToolkit]):
    SYSTEM_PROMPT = (
        "You're an AWS Data Lake Developer Agent with access to tools to interact with the "
        "AWS Data Lake, including uploading, downloading, copying, moving, and deleting files, "
        "as well as managing buckets and directories..."
    )
    state_schema = DataLakeDevAgent_Schema

    def __init__(
        self,
        datalake_client: AWSDataLake | None = None,
        llm: BaseChatModel | None = None,
        verbose: bool = True,
    ) -> None:
        toolkit = DataLakeToolkit(datalake_client=datalake_client)
        super().__init__(toolkit=toolkit, llm=llm, verbose=verbose)

    def save_graph_image(
        self, output_path: str = "images/datalake_agent_graph.png"
    ) -> None:
        super().save_graph_image(output_path)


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
