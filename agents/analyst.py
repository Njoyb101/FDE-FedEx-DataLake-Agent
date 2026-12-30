from agents.base_agent import BaseToolAgent
from schemas.agents import InsightsAnalystAgent_Schema
from tools.analyst import AnalystToolKit


class AnalystAgent(BaseToolAgent[InsightsAnalystAgent_Schema, AnalystToolKit]):
    state_schema = InsightsAnalystAgent_Schema

    def __init__(self, toolkit: AnalystToolKit | None = None, verbose: bool = True, **kwargs) -> None:
        super().__init__(toolkit=toolkit or AnalystToolKit(), verbose=verbose, **kwargs)

    # Overrides _build_prompt to preserve your exact string-based prompt
    def _build_prompt(self, state: InsightsAnalystAgent_Schema) -> str:
        return f"""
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
            {state.messages!s}
        """

    def save_graph_image(
        self, output_path: str = "images/analyst_agent_graph.png"
    ) -> None:
        super().save_graph_image(output_path)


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
            part.get("text", "")
            if isinstance(part, dict)
            else getattr(part, "text", str(part))
            for part in content
        )

    with open("./sample_results/analyst_agent_response.md", "w", encoding="utf-8") as f:
        f.write(str(content))

    print("response is written successfully...")
