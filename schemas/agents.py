from langchain_core.messages import AnyMessage
from pydantic import BaseModel


class WebberAgentSchema(BaseModel):
    messages: list[AnyMessage]
    