import os
import subprocess
import tempfile

from langchain.tools import BaseTool, tool


class AnalystToolKit:
    """
    # Encapsulates all tools available to the Analyst Agent.
    ## Security Aspects :
    > Instead of executing Python in your main process, spin up an ephemeral container with no network access and read-only access to the data.
    """

    def __init__(self):
        self.tools: list[BaseTool] = [self.run_python_code]
        self.tools_by_name: dict[str, BaseTool] = {t.name: t for t in self.tools}

    @staticmethod
    @tool
    def run_python_code(code: str):
        """Use this tool to execute Python code and return its result. Use it as your
        dedicated Python code executor tool. The input should be valid Python code formatted as a string.

        Args:
            code (str): The Python code to execute.

        Returns:
            The result of the executed code if available, otherwise the captured output.

        Examples for tool arguments:
            Single expression:
                {"code": "1 + 2"}

            Multiple lines; the last expression is returned:
                {"code": "values = [1, 2, 3]\\nsum(values)"}

            A loop with an indented body:
                {"code": "for value in [1, 2, 3]:\\n    print(value)"}

            Pandas Code to analyze data:
                {"code": "import pandas as pd\\ndf = pd.DataFrame({'a': [1, 2, 3]})\\ndf['a'].sum()"}

            In the argument string, use `\\n` between lines and spaces after it for
            Python indentation. Pass the code as a string in `code`; do not include
            Markdown fences.
        """
        uploads_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "uploads")
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as tmp_file:
            tmp_file.write(code)
            script_path = tmp_file.name

        try:
            # fmt:off
            cmd = [
                "docker", "run", "--rm",
                "--network", "none",                          # Block all internet/network access
                "--memory", "512m",                           # Prevent memory exhaustion
                "--cpus", "1.0",                              # Limit CPU usage
                "-v", f"{uploads_dir}:/app/uploads:ro",       # Mount uploads as READ-ONLY
                "-v", f"{script_path}:/app/script.py:ro",     # Mount generated script as READ-ONLY
                "-w", "/app",
                "python:3.13-slim",                           # Or a custom image with pandas/numpy pre-installed
                "python", "/app/script.py"
            ]
            # fmt:on
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                return f"Execution Error:\n{result.stderr.strip()}"
            return result.stdout.strip() or "Code executed successfully (no output)."

        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out after 30 seconds."
        finally:
            if os.path.exists(script_path):
                os.remove(script_path)
