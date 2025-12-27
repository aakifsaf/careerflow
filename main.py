import os
from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from dotenv import load_dotenv

# 1. Load keys
load_dotenv()

# 2. Configure the Brain
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    verbose=True,
    temperature=0.6,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# 3. Create the Tool "The Native CrewAI Way"
# This avoids the Pydantic validation errors by using CrewAI's own BaseTool
class JobSearchTool(BaseTool):
    name: str = "JobSearchTool"
    description: str = "Search the web for job postings. Useful for finding company names and URLs."

    def _run(self, query: str) -> str:
        # We initialize the search engine here to avoid connection issues
        search_engine = DuckDuckGoSearchRun()
        return search_engine.run(query)

# Instantiate the tool
search_tool = JobSearchTool()

# 4. Define the Agent
scout_agent = Agent(
    role='Senior Job Researcher',
    goal='Find 3 recent, relevant job postings for a Junior Python Developer.',
    backstory="""You are an expert tech recruiter. You are known for finding 
    hidden job opportunities. You prefer recent postings from the last week.
    You ignore spammy listings and focus on quality companies.""",
    tools=[search_tool],  # Now passing a native CrewAI tool
    llm=llm,
    verbose=True
)

# 5. Define the Task
search_task = Task(
    description="""
    Search for "Junior Python Developer remote jobs December 2025". 
    Find at least 3 distinct job listings.
    Include the Company Name, Job Title, and a URL if found.
    """,
    expected_output="A list of 3 job postings with Company, Role, and URL.",
    agent=scout_agent
)

# 6. Run the Crew
career_crew = Crew(
    agents=[scout_agent],
    tasks=[search_task],
    verbose=True
)

print("### STARTING CAREERFLOW AGENT ###")
result = career_crew.kickoff()

print("\n\n########################")
print("## FINAL RESULT BELOW ##")
print("########################\n")
print(result)