import os
import base64
from email.message import EmailMessage
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from crewai import Agent, Task, Crew
from crewai.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from dotenv import load_dotenv
from pypdf import PdfReader


load_dotenv()

# --- CONFIGURATION ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    verbose=True,
    temperature=0.3,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# --- CUSTOM TOOLS ---
class JobSearchTool(BaseTool):
    name: str = "JobSearchTool"
    description: str = "Search the web for job postings."

    def _run(self, query: str) -> str:
        try:
            wrapper = DuckDuckGoSearchAPIWrapper(max_results=5)
            search = DuckDuckGoSearchRun(api_wrapper=wrapper)
            return search.run(query)
        except Exception as e:
            return f"Search failed: {str(e)}"

class GmailService:
    def get_service(self):
        creds = Credentials.from_authorized_user_file('token.json')
        return build('gmail', 'v1', credentials=creds)

class GmailDraftTool(BaseTool):
    name: str = "GmailDraftTool"
    description: str = "Creates a draft email in Gmail. Input: 'to_email|subject|body'"

    def _run(self, input_string: str) -> str:
        try:
            parts = input_string.split('|')
            if len(parts) < 3: return "Error: Input format must be to|sub|body"
            to_email, subject, body = parts[0], parts[1], parts[2]
            
            service = GmailService().get_service()
            message = EmailMessage()
            message.set_content(body)
            message['To'] = to_email
            message['Subject'] = subject
            encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode()
            create_message = {'message': {'raw': encoded_message}}
            
            draft = service.users().drafts().create(userId="me", body=create_message).execute()
            return f"Draft created successfully! ID: {draft['id']}"
        except Exception as e:
            return f"Error creating draft: {str(e)}"

class GmailMonitorTool(BaseTool):
    name: str = "GmailMonitorTool"
    description: str = "Searches inbox for recent interview emails."

    def _run(self, query: str) -> str:
        try:
            service = GmailService().get_service()
            results = service.users().messages().list(userId='me', q='subject:(interview OR assignment) newer_than:2d').execute()
            messages = results.get('messages', [])
            if not messages: return "No new interview updates."
            
            email_contents = []
            for msg in messages[:2]:
                txt = service.users().messages().get(userId='me', id=msg['id']).execute()
                email_contents.append(f"Snippet: {txt.get('snippet', '')}")
            return "\n".join(email_contents)
        except Exception as e:
            return f"Error: {str(e)}"

class PDFReadTool(BaseTool):
    name: str = "PDFReadTool"
    description: str = "Reads text from a PDF file. Input: file path (e.g., 'resume.pdf')"

    def _run(self, file_path: str) -> str:
        try:
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text if text.strip() else "Error: No text found in PDF (scanned image?)."
        except Exception as e:
            return f"Error reading PDF: {str(e)}"

# Initialize Tools
search_tool = JobSearchTool()
gmail_draft_tool = GmailDraftTool()
gmail_monitor_tool = GmailMonitorTool()
pdf_tool = PDFReadTool()

# --- AGENTS ---

scout = Agent(
    role='Headhunter',
    goal='Find a job and the specific hiring manager email.',
    backstory="You search for jobs. You try to find a contact email. If none found, use 'careers@company.com'.",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

profiler = Agent(
    role='Career Strategist',
    goal='Ensure the candidate is qualified before applying.',
    backstory="""You are a strict gatekeeper. You read the resume and the job. 
    You calculate a Match Score (0-100%).
    If Score < 70%, you mark the job as 'REJECTED'.
    If Score > 70%, you mark it as 'APPROVED' and list the key selling points.""",
    tools=[pdf_tool],
    llm=llm,
    verbose=True
)

writer = Agent(
    role='Candidate Ghostwriter',
    goal='Draft emails acting AS THE CANDIDATE (First Person Perspective).',
    backstory="""You are the candidate themselves. You NEVER speak as a third party. 
    You DO NOT say "I recommend this candidate." 
    You ALWAYS say "I am writing to apply..." or "My experience with Python..."
    Your tone is professional, confident, and direct.
    You sign off as "Candidate" (or the name found in the resume).""",
    tools=[gmail_draft_tool],
    llm=llm,
    verbose=True
)

# prepper = Agent(
#     role='Interview Coach',
#     goal='Monitor inbox and prepare the candidate.',
#     backstory="You check for interview invites. If found, you generate 3 relevant technical questions.",
#     tools=[gmail_monitor_tool],
#     llm=llm,
#     verbose=True
# )

# --- TASKS ---

task_search = Task(
    description="Search for 'Junior Python Developer remote jobs'. Find 1 job with Company Name and Email.",
    expected_output="Job details with Email Address.",
    agent=scout
)

task_analyze = Task(
    description="""
    1. Use PDFReadTool to read 'resume.pdf'.
    2. Compare the resume skills with the job found by the Scout.
    3. Determine: 'APPROVED' or 'REJECTED'.
    4. Provide the Logic/Selling Points.
    """,
    expected_output="Analysis Report with Decision (APPROVED/REJECTED).",
    agent=profiler,
    context=[task_search]
)

task_draft = Task(
    description="""
    1. Look at the Analysis Report.
    2. IF APPROVED: Draft a cold email using GmailDraftTool. 
       - CRITICAL: Write in the FIRST PERSON ("I", "Me"). 
       - Say: "I am interested in..." NOT "We represent..."
       - Format: 'email|subject|body'.
    3. IF REJECTED: Return "Job skipped due to low match."
    """,
    expected_output="Draft confirmation or Skip message.",
    agent=writer,
    context=[task_analyze]
)

# task_monitor = Task(
#     description="Check inbox for 'Interview' keywords. Summarize findings.",
#     expected_output="Inbox summary.",
#     agent=prepper
# )

# --- CREW ---

# crew = Crew(
#     agents=[scout, profiler, writer, prepper],
#     tasks=[task_search, task_analyze, task_draft, task_monitor],
#     verbose=True
# )
crew = Crew(
    agents=[scout, profiler, writer],
    tasks=[task_search, task_analyze, task_draft],
    verbose=True
)

if __name__ == "__main__":
    print("### LAUNCHING CAREERFLOW 4.1 (GHOSTWRITER MODE) ###")
    result = crew.kickoff()
    print(result)