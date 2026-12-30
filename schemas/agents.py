from typing import Literal

from langchain_core.messages import AnyMessage
from pydantic import BaseModel


class WebberAgentSchema(BaseModel):
    messages: list[AnyMessage]


class DataLakeDevAgent_Schema(BaseModel):
    messages: list[AnyMessage]


class InsightsAnalystAgent_Schema(BaseModel):
    messages: list[AnyMessage]


class MainAgent_Schema(BaseModel):
    messages: list[AnyMessage]
    route: Literal["datalake", "analyst", "web", "pseudo"] 