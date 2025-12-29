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

load_dotenv()

# --- CONFIGURATION ---
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    verbose=True,
    temperature=0.3,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# --- CUSTOM TOOLS ---

class GmailService:
    def get_service(self):
        creds = Credentials.from_authorized_user_file('token.json')
        return build('gmail', 'v1', credentials=creds)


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


# Initialize Tools

gmail_monitor_tool = GmailMonitorTool()


# --- AGENTS ---


prepper = Agent(
    role='Interview Coach',
    goal='Monitor inbox and prepare the candidate.',
    backstory="You check for interview invites. If found, you generate 3 relevant technical questions.",
    tools=[gmail_monitor_tool],
    llm=llm,
    verbose=True
)

# --- TASKS ---


task_monitor = Task(
    description="Check inbox for 'Interview' keywords. Summarize findings.",
    expected_output="Inbox summary.",
    agent=prepper
)

# --- CREW ---

crew = Crew(
    agents=[prepper],
    tasks=[task_monitor],
    verbose=True
)

if __name__ == "__main__":
    print("### LAUNCHING MONITOR AGENT ###")
    result = crew.kickoff()
    print(result)