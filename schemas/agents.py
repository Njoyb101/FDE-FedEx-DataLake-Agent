from typing import Literal

from langchain_core.messages import AnyMessage
from pydantic import BaseModel

from utils.graph_utils import Route


class WebberAgentSchema(BaseModel):
    messages: list[AnyMessage]


class DataLakeDevAgent_Schema(BaseModel):
    messages: list[AnyMessage]


class InsightsAnalystAgent_Schema(BaseModel):
    messages: list[AnyMessage]


class MainAgent_Schema(BaseModel):
    messages: list[AnyMessage]
    route: Literal[Route.DATALAKE, Route.ANALYST, Route.WEB] = Route.WEB 