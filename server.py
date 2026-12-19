# Project 1: Agentic RAG with CrewAI + LitServe (code transcribed from the PDF)
from dotenv import load_dotenv
load_dotenv()

from crewai import Crew, Agent, Task, LLM
import litserve as ls
from tools import FirecrawlWebSearchTool, VectorDBSearchTool


class AgenticRAGAPI(ls.LitAPI):
    def setup(self, device):
        # 1) LLM: local llama3.2:1b served by Ollama
        llm = LLM(model="ollama/llama3.2:1b")

        # 2) Researcher agent + task (uses both tools)
        researcher_agent = Agent(
            role="Senior Researcher",
            goal="Research about the user query...",
            backstory="You are a skilled researcher...",
            tools=[FirecrawlWebSearchTool(), VectorDBSearchTool()],
            llm=llm,
        )
        researcher_task = Task(
            description="Research about: {query}",
            expected_output="Relevant context and insights about the query.",
            agent=researcher_agent,
        )

        # 3) Writer agent + task
        writer_agent = Agent(
            role="Senior Writer",
            goal="Use the insight to answer user query...",
            backstory="You are a skilled writer...",
            llm=llm,
        )
        writer_task = Task(
            description="Use the insights to answer: {query}",
            expected_output="A clear, well-written answer to the query.",
            agent=writer_agent,
        )

        # 4) Crew
        self.crew = Crew(
            agents=[researcher_agent, writer_agent],
            tasks=[researcher_task, writer_task],
        )

    # 5) Decode request
    def decode_request(self, request):
        return request["query"]

    # 6) Predict
    def predict(self, query):
        return self.crew.kickoff(inputs={"query": query})

    # 7) Encode response
    def encode_response(self, output):
        return {"output": output}


if __name__ == "__main__":
    server = ls.LitServer(AgenticRAGAPI())
    server.run(port=8000)
