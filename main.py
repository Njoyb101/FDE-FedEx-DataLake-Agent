from pathlib import Path

from agents.router import MainAgentOrchestrator


def main():

    orchestrator = MainAgentOrchestrator()
    # orchestrator.save_graph_image()

    query = input("Enter your query: ")
    response = orchestrator.run(query)

    # Print just the final agent's reply cleanly
    final_answer = response["messages"][-1].content
    print(f"\nFinal Answer:\n{final_answer}")

    # Ensure output folder exists before writing full trace
    output_file = Path("sample_results/main_agent_response.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(str(response), encoding="utf-8")


if __name__ == "__main__":
    main()
