import streamlit as st
import os
import signal
import threading
import sys
from pypdf import PdfReader
import time
from langchain_core.callbacks import BaseCallbackHandler

class StreamlitCallback(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.text += f"🔧 **Tool Used:** {serialized.get('name')}\n"
        self.container.info(self.text)
        
    def on_agent_action(self, action, **kwargs):
        self.text += f"🤖 **Thinking:** {action.log[:100]}...\n"
        self.container.info(self.text)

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

    search_query = st.text_input("Target Role", value="Python Developer")
    st.markdown("---")
    st.caption("v4.3 Stable | Signal Patch Active")

# --- CORE LOGIC ---
def run_careerflow_crew(query, output_container):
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
# 1. SCOUT: The "Sniper"
    # We give it a "Research" goal, not just a "Search" goal.
    scout = Agent(
            role='Job Data Miner',
            goal='Extract structured job data from DIRECT company application pages.',
            backstory="""You are a specialized crawler. You ignore generic job boards (LinkedIn, Indeed, Glassdoor).
            You ONLY look for direct recruitment pages hosted on ATS platforms like Greenhouse, Lever, Ashby, or Workable.
            
            You do not speak. You do not write paragraphs.
            You take search results and convert them into a single valid JSON object.
            
            CRITICAL: If you cannot find a specific recruiter email, set the "email" field to "insert_email@example.com".
            """,
            tools=[search_tool], 
            llm=llm,
            verbose=True,
            max_iter=3,          
            max_execution_time=50,  
            handle_parsing_errors=True,
            cache=True
        )

    # 2. PROFILER: The "Resume Doctor"
    # It now extracts specific keywords to make the email sound smart.
    profiler = Agent(
            role='Data Analyst',
            goal='Extract structured match data from resume and job.',
            backstory="""You are a precise data extractor.
            You DO NOT write paragraphs. You DO NOT write lists.
            You ONLY output valid JSON.
            """,
            tools=[file_tool],
            llm=llm,
            verbose=True,
            max_iter=1,
            max_execution_time=45,
            handle_parsing_errors=True
        )

    # 3. WRITER: The "Cold Email Expert"
    # Uses a proven framework instead of generic text.
    writer = Agent(
            role='Executive Ghostwriter',
            goal='Draft email based on structured data.',
            backstory="""You are an automated drafter.
            You receive two JSON reports.
            1. Job Data (contains the email).
            2. Analysis Data (contains the "hook" and "status").
            
            If status is 'REJECTED', return "Skipped".
            If status is 'APPROVED', use the GmailTool to draft the mail.
            """,
            tools=[gmail_draft],
            llm=llm,
            verbose=True,
            max_iter=1,              # One shot only
            max_execution_time=50,
            handle_parsing_errors=True
        )

    # --- TASKS (More Complex & Linked) ---

    task_search = Task(
            description=f"""
            1. CONSTRUCT A ROBUST QUERY: Do not just search '{query}'. 
            Instead, use a specific boolean search string to find direct ATS links.
            Use this format: 'site:greenhouse.io OR site:lever.co OR site:workable.com "{query}"'
            
            2. GET DETAILS: Find the first relevant job listing. Extract the Company Name, Role, and URL.
            
            3. OUTPUT STRICT JSON ONLY. No text before or after.
            
            REQUIRED JSON SCHEMA:
            {{
                "company": "Company Name",
                "role": "Job Title",
                "url": "https://link-to-job",
                "email": "actual_email@company.com" OR "insert_email@example.com",
                "description": "Short summary of the job requirements (max 3 sentences)"
            }}
            """,
            expected_output="A JSON object containing the job details.",
            agent=scout
        )

    task_analyze = Task(
            description="""
            1. Read 'resume.pdf'.
            2. Parse the JSON OUTPUT provided by the 'Job Data Miner' (Scout) to get the job description.
            3. OUTPUT A STRICT JSON OBJECT containing your decision.
            
            REQUIRED JSON SCHEMA:
            {
                "status": "APPROVED" or "REJECTED",
                "hook_sentence": "I saw you need [Requirement]...",
                "missing_skills": ["Skill A"]
            }
            """,
            expected_output="A JSON object containing the decision.",
            agent=profiler,
            context=[task_search] # This passes the Scout's JSON output here
        )

    task_draft = Task(
            description="""
            INPUTS: 
            - You have the JSON from 'Job Data Miner' (Scout).
            - You have the JSON from 'Data Analyst' (Profiler).
            
            STEPS:
            1. Check the 'status' field in the Analyst's JSON.
            - IF "REJECTED": Return "Job skipped: Low Match". STOP HERE.
            
            2. IF "APPROVED":
            - Extract 'email' from the Scout's JSON.
            - Extract 'hook_sentence' from the Analyst's JSON.
            - Extract 'company' and 'role' from the Scout's JSON.
            
            3. DRAFTING:
            - SUBJECT: Application for {role} - {company}
            - BODY: Start immediately with the 'hook_sentence'. Then add 1-2 sentences about looking forward to connecting. Keep it under 100 words.
            - Signature: "Candidate"
            
            4. TOOL ACTION:
            - Use GmailDraftTool with format: 'email|subject|body'
            """,
            expected_output="A confirmation string containing the Draft ID.",
            agent=writer,
            context=[task_search, task_analyze] 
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
            st.subheader("Active Mission")
            
            # 1. Slider for Batch Size
            target_count = st.slider("Jobs to Hunt", min_value=1, max_value=5, value=1)
            
            # 2. Slider for Safety Delay (User control)
            safety_delay = st.slider("Safety Delay (Seconds)", min_value=30, max_value=120, value=60, help="Wait time between searches to avoid bot detection.")
            
            if st.button("🚀 DEPLOY SQUAD"):
            # Create a placeholder in the sidebar for live logs
                with st.sidebar:
                    st.markdown("### 🧠 Agent Thoughts")
                    live_log = st.empty()
                progress_bar = st.progress(0, text="Initializing...")
                status_box = st.empty()
                results_log = ""
                
                for i in range(target_count):
                    # --- STEP A: Run the Agent ---
                    current_job_num = i + 1
                    status_box.info(f"🤖 HUNTING JOB #{current_job_num} of {target_count}...")
                    
                    try:
                        # Run the Crew Logic
                        result = run_careerflow_crew(search_query, live_log)
                        
                        # Log the result
                        if "Job skipped" in str(result):
                            results_log += f"❌ Job #{current_job_num}: REJECTED (Low Match)\n"
                        else:
                            results_log += f"✅ Job #{current_job_num}: DRAFTED in Gmail\n"
                        
                        # Update the on-screen log immediately
                        st.toast(f"Job #{current_job_num} Processed!")
                        
                    except Exception as e:
                        st.error(f"Error on Job #{current_job_num}: {e}")
                        results_log += f"⚠️ Job #{current_job_num}: FAILED ({e})\n"

                    # Update main progress bar
                    progress_bar.progress((current_job_num) / target_count, text=f"Completed {current_job_num}/{target_count}")

                    # --- STEP B: The Safety Delay (Only if not the last job) ---
                    if current_job_num < target_count:
                        with st.spinner(f"❄️ Cooling down for {safety_delay} seconds to evade detection..."):
                            time_left = safety_delay
                            # Create a sub-progress bar for the countdown
                            delay_bar = st.progress(0)
                            
                            for t in range(safety_delay):
                                time.sleep(1)
                                time_left -= 1
                                # Update the countdown bar
                                delay_bar.progress((t + 1) / safety_delay, text=f"Next search in {time_left}s...")
                            
                            # Clean up the delay bar
                            delay_bar.empty()

                # --- FINISH ---
                status_box.success("✅ Batch Mission Complete!")
                st.markdown("### 📝 Batch Report")
                st.markdown(f"""<div class="report-box" style="white-space: pre-wrap;">{results_log}</div>""", unsafe_allow_html=True)
                st.balloons()

    with col2:
        st.info("💡 Keep your resume updated in `my_resume.txt`.")

with tab2:
    st.subheader("Inbox Watcher")
    if st.button("🔄 Check for Interview Invites"):
        with st.spinner("Accessing Gmail..."):
            tool = GmailMonitorTool()
            res = tool._run("")
            st.text_area("Recent Updates", value=res, height=300)