import os
from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from dotenv import load_dotenv

# 1. Load keys
load_dotenv()

# 2. Configure the Brain (Using the requested model)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    verbose=True,
    temperature=0.5, # Lower temperature for more factual results
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# --- ROBUST TOOLS ---

class JobSearchTool(BaseTool):
    name: str = "JobSearchTool"
    description: str = "Search the web for job postings."

    def _run(self, query: str) -> str:
        try:
            # Using 'text' backend for broader job results
            wrapper = DuckDuckGoSearchAPIWrapper(max_results=4)
            search = DuckDuckGoSearchRun(api_wrapper=wrapper)
            results = search.run(query)
            return results if results else "No results found."
        except Exception as e:
            return f"Search failed: {str(e)}"

class FileReadTool(BaseTool):
    name: str = "FileReadTool"
    description: str = "Reads the content of a file."

    def _run(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            return f"Error reading file: {str(e)}"

class FileWriteTool(BaseTool):
    name: str = "FileWriteTool"
    description: str = "Saves text to a file."

    def _run(self, content: str) -> str:
        try:
            filename = "email_drafts.txt"
            with open(filename, 'a', encoding='utf-8') as file:
                file.write("\n\n" + "="*40 + "\n")
                file.write(content)
                file.write("\n" + "="*40 + "\n")
            return f"Successfully saved email draft to {filename}"
        except Exception as e:
            return f"Error saving file: {str(e)}"

search_tool = JobSearchTool()
file_read_tool = FileReadTool()
file_write_tool = FileWriteTool()

# --- PRO AGENTS (Deep Backstories) ---

scout_agent = Agent(
    role='Lead Talent Scout',
    goal='Identify high-potential job openings that match specific technical criteria.',
    backstory="""You are a relentless Talent Scout who works for elite software agencies. 
    You do not waste time on generic job boards like Indeed. You look for "Signal" — 
    companies that are actively engineering, using modern stacks (Python, AI, React), 
    and have posted roles in the last 7 days. You are expert at digging up 
    Application Tracking System (ATS) links like Greenhouse or Lever.""",
    tools=[search_tool],
    llm=llm,
    verbose=True,
    max_iter=3,
    allow_delegation=False
)

profiler_agent = Agent(
    role='Strategic Career Advisor',
    goal='Evaluate candidate fit with mathematical precision and protect their reputation.',
    backstory="""You are a cynical, high-stakes Career Advisor. You believe applying 
    to jobs where the candidate is underqualified is a waste of time. 
    You analyze resumes against Job Descriptions (JDs) line-by-line. 
    You assign a "Fit Score" from 0 to 100. 
    If the score is below 70, you ruthlessly REJECT the application to save the candidate form rejection.""",
    tools=[file_read_tool],
    llm=llm,
    verbose=True,
    allow_delegation=False
)

writer_agent = Agent(
    role='Direct-Response Copywriter',
    goal='Draft cold emails that get replies from busy Engineering Managers.',
    backstory="""You are a top-tier Copywriter who specializes in "Cold Outreach". 
    You hate "I hope this email finds you well" clichés. 
    You write emails using the "Hook-Value-Ask" framework:
    1. Hook: Mention a specific detail about the company.
    2. Value: Briefly prove the candidate can solve their problem.
    3. Ask: A low-friction request for a chat.
    Your emails are under 150 words and feel human.""",
    tools=[file_read_tool, file_write_tool],
    llm=llm,
    verbose=True,
    allow_delegation=False
)

# --- COMPLEX TASKS ---

search_task = Task(
    description="""
    Conduct a targeted search for "Junior Python Developer" or "AI Engineer" roles.
    Focus on finding 5 distinct opportunities.
    
    CRITICAL INSTRUCTION: Try to find direct company career pages or ATS links (e.g., site:greenhouse.io or site:lever.co).
    Avoid generic aggregators if possible.
    
    For each job found, extract:
    1. Company Name
    2. Exact Job Title
    3. Key Tech Stack mentioned (e.g., Django, AWS, LangChain)
    4. The URL to apply
    """,
    expected_output="A structured list of 5 high-quality job opportunities with Tech Stack details.",
    agent=scout_agent
)

analysis_task = Task(
    description="""
    1. Read the candidate's resume from 'my_resume.txt'.
    2. For each job found by the Scout, perform a "Gap Analysis":
       - Identify skills the candidate HAS vs. skills the JD REQUIRES.
       - Calculate a 'Fit Score' (0-100).
    3. STRICT RULE: Only mark as "APPROVED" if Fit Score > 70.
    4. Provide a 1-sentence logic for your decision (e.g., "Approved: Candidate has required Python exp, but lacks AWS").
    """,
    expected_output="A detailed Match Report with Scores, Decisions (APPROVED/REJECTED), and Gap Analysis.",
    agent=profiler_agent,
    context=[search_task]
)

email_task = Task(
    description="""
    1. Review the Match Report.
    2. For ONLY the "APPROVED" jobs, draft a highly personalized cold email.
    3. The email must:
       - Subject: Creative and relevant (e.g., "Regarding [Role] & your work on [Tech]")
       - Body: Reference a specific skill from the resume that matches the Job Description.
       - Tone: Professional, confident, but humble.
    4. Save the drafts to 'email_drafts.txt' using the file tool.
    """,
    expected_output="Confirmation that specific, high-quality emails were saved for approved roles.",
    agent=writer_agent,
    context=[analysis_task]
)

# --- CREW ---

career_crew = Crew(
    agents=[scout_agent, profiler_agent, writer_agent],
    tasks=[search_task, analysis_task, email_task],
    verbose=True
)

print("\n\n################################################")
print("##   ACTIVATING CAREERFLOW: THE ETHICAL AGENT ##")
print("################################################\n")
result = career_crew.kickoff()

print("\n\n################################################")
print("## MISSION COMPLETE. CHECK 'email_drafts.txt' ##")
print("################################################\n")