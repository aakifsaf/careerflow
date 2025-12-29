import streamlit as st
import os
import signal
import threading
import sys
from pypdf import PdfReader

# --- NUCLEAR FIX FOR SIGNAL ERROR ---
# This block prevents the "ValueError: signal only works in main thread" crash.
# It tells Python to ignore signal registration attempts if we are running inside Streamlit.
def patch_signal_handler():
    original_signal = signal.signal

    def safe_signal(sig, handler):
        # If we are not in the main thread, do nothing (ignore the error)
        if threading.current_thread() is not threading.main_thread():
            return None
        # If we are in the main thread, behave normally
        return original_signal(sig, handler)

    # Apply the patch
    signal.signal = safe_signal

# Run the patch immediately
patch_signal_handler()
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
# ------------------------------------

from dotenv import load_dotenv
from crewai import Agent, Task, Crew
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from crewai.tools import BaseTool

# Import tools from main.py
# Ensure main.py is in the same folder!
from main import JobSearchTool, GmailDraftTool, GmailMonitorTool, PDFReadTool, GmailService

# --- PAGE CONFIG ---
st.set_page_config(page_title="CareerFlow HQ", page_icon="🚀", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    .stButton>button { background-color: #00D26A; color: white; border-radius: 5px; height: 3em; width: 100%; }
    .report-box { background-color: #262730; padding: 20px; border-radius: 10px; margin-bottom: 10px; border-left: 5px solid #00D26A; }
</style>
""", unsafe_allow_html=True)

st.title("🚀 CareerFlow: AI Agent Command Center")
st.markdown("### The Autonomous Job Application System")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Mission Control")
    
    if os.getenv("GOOGLE_API_KEY"):
        st.success("✅ Google AI Connected")
    else:
        st.error("❌ Google API Key Missing")

    # Resume Preview
    st.subheader("📄 Resume Data")
        
    # SINGLE SOURCE OF TRUTH CHECK
    if os.path.exists("resume.pdf"):
        st.markdown('<div class="status-badge status-ok">● PDF Resume Loaded</div>', unsafe_allow_html=True)
        
        # Smart Preview: Extract text on the fly for the UI
        try:
            reader = PdfReader("resume.pdf")
            text_preview = ""
            for page in reader.pages[:1]: # Read first page only for preview
                text_preview += page.extract_text()
            
            with st.expander("👁️ View Resume Content"):
                st.caption(text_preview[:500] + "...")
        except:
            st.warning("Could not preview PDF text.")
    else:
        st.markdown('<div class="status-badge status-err">● resume.pdf Missing!</div>', unsafe_allow_html=True)
        st.error("Please add 'resume.pdf' to the project folder.")

    search_query = st.text_input("Target Role", value="Python Developer internship")
    st.markdown("---")
    st.caption("v4.3 Stable | Signal Patch Active")

# --- CORE LOGIC ---
def run_careerflow_crew(query):
    load_dotenv()
    
    # 1. Setup Brain
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        verbose=True,
        temperature=0.4,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    # 2. Setup Tools
    search_tool = JobSearchTool()
    gmail_draft = GmailDraftTool()
    file_tool = PDFReadTool()
    
    # 3. Setup Agents
    scout = Agent(
        role='Headhunter',
        goal=f'Find a high-quality job for: {query}',
        backstory="You search for jobs and prioritize finding a direct email.",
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
        tools=[file_tool],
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
        You sign off as the name found in the resume.""",
        tools=[gmail_draft],
        llm=llm,
        verbose=True
    )


    # 4. Setup Tasks
    task_search = Task(
        description=f"Search for '{query} '. Find 1 promising job. Return Company Name, job role, description and Email.",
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
        - Use the email found during job search for writing draft
        - Format: 'email|subject|body'.
        3. IF REJECTED: Return "Job skipped due to low match."
        """,
        expected_output="Draft confirmation or Skip message.",
        agent=writer,
        context=[task_analyze]
    )


    # 5. Run Crew
    crew = Crew(
        agents=[scout, profiler, writer],
        tasks=[task_search, task_analyze, task_draft],
        verbose=True
    )
    
    return crew.kickoff()

# --- UI LAYOUT ---
tab1, tab2 = st.tabs(["⚡ Run Agents", "📬 Inbox Monitor"])

with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Active Operation")
        if st.button("🚀 DEPLOY SQUAD (Start Search)"):
            with st.status("🤖 Agents Working...", expanded=True) as status:
                st.write("🔍 Scout is searching the web...")
                try:
                    result = run_careerflow_crew(search_query)
                    status.update(label="✅ Mission Complete!", state="complete", expanded=False)
                    st.markdown("### 🏁 Final Mission Report")
                    st.markdown(f"""<div class="report-box">{result}</div>""", unsafe_allow_html=True)
                    st.success("Check your Gmail 'Drafts' folder!")
                except Exception as e:
                    st.error(f"Agent Failure: {str(e)}")
                    st.stop()

    with col2:
        st.info("💡 Keep your resume updated in `my_resume.txt`.")

with tab2:
    st.subheader("Inbox Watcher")
    if st.button("🔄 Check for Interview Invites"):
        with st.spinner("Accessing Gmail..."):
            tool = GmailMonitorTool()
            res = tool._run("")
            st.text_area("Recent Updates", value=res, height=300)