from enum import StrEnum


class Route(StrEnum):
    """Defines conditional routing keys."""

    TOOL = "tool_node"
    END = "end"
    WEB = "webber"
    DATALAKE = "datalake"
    ANALYST = "insightsanalyst"



class Node(StrEnum):
    """Defines Node names in the langgraph"""

    LLM = "llm_node"
    TOOL = "tool_node"
    ROUTER = "route"
    WEB = "webber"
    DATALAKE = "datalake"
    ANALYST = "insightsanalyst"