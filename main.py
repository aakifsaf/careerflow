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

# --- TOOLS ---

class JobSearchTool(BaseTool):
    name: str = "JobSearchTool"
    description: str = "Search the web for job postings."

    def _run(self, query: str) -> str:
        search_engine = DuckDuckGoSearchRun()
        return search_engine.run(query)

class FileReadTool(BaseTool):
    name: str = "FileReadTool"
    description: str = "Reads the content of a file. Input should be the file path."

    def _run(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"

search_tool = JobSearchTool()
file_tool = FileReadTool()

# --- AGENTS ---

# Agent 1: The Scout
scout_agent = Agent(
    role='Senior Job Researcher',
    goal='Find recent job postings.',
    backstory="You are an expert tech recruiter. You ignore spam and focus on quality.",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

# Agent 2: The Profiler (NEW)
profiler_agent = Agent(
    role='Personal Career Coach',
    goal='Analyze if a job is a good fit for the candidate.',
    backstory="""You are a brutally honest career coach. 
    You read the candidate's resume and the job description.
    You only recommend applying if the match score is above 70%.
    You highlight missing skills that are critical.""",
    tools=[file_tool],
    llm=llm,
    verbose=True
)

# --- TASKS ---

# Task 1: Search
search_task = Task(
    description="""
    Search for "Junior Python Developer remote jobs December 2025". 
    Find at least 3 distinct job listings.
    Return the Company Name, Role, and a short description for each.
    """,
    expected_output="A list of 3 job postings.",
    agent=scout_agent
)

# Task 2: Analyze (NEW)
analysis_task = Task(
    description="""
    1. Read the candidate's resume from 'my_resume.txt'.
    2. Compare the resume against the 3 jobs found in the previous task.
    3. For each job, calculate a Match Score (0-100).
    4. Provide a 'Decision': APPLY or SKIP.
    5. List 'Missing Skills' for each job.
    """,
    expected_output="A structured analysis of the jobs with Match Scores and Decisions.",
    agent=profiler_agent,
    context=[search_task] # This passes the Scout's results to the Profiler
)

# --- CREW ---

career_crew = Crew(
    agents=[scout_agent, profiler_agent],
    tasks=[search_task, analysis_task],
    verbose=True
)

print("### STARTING CAREERFLOW AGENT ###")
result = career_crew.kickoff()

print("\n\n########################")
print("## FINAL ANALYSIS ##")
print("########################\n")
print(result)