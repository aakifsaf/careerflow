
# 🚀 CareerFlow: Autonomous Job Application Agent

**CareerFlow** is an autonomous AI agent system that automates the tedious process of job hunting. It employs a multi-agent architecture to scout for jobs on ATS platforms, analyze resume fit, and draft hyper-personalized emails directly in the user's Gmail—complete with PDF attachments. It also features a passive monitoring agent to watch for interview invites.

> **"Sleep while your Agent hunts."**

----------

## 🌟 Key Features

-   **🕵️‍♂️ ATS-Sniper Scout:** Bypasses generic job boards to hunt directly on Applicant Tracking Systems (Greenhouse, Lever, Ashby) for active listings.
    
-   **🧠 PDF Resume Profiler:** Reads your actual `resume.pdf`, extracts skills, and calculates a 0-100% Match Score against the job description.
    
-   **✍️ Ghostwriter Engine:** Drafts emails in the **First Person** ("I applied...") using a "Hook-Value-Ask" framework.

-   * **📬 Inbox Watcher:** A passive agent that scans your inbox for keywords (e.g., "Interview", "Schedule") and alerts you on the dashboard.
    
-   **📧 Gmail API Integration:** Creates real drafts in your Gmail account and automatically attaches your PDF resume.
    
-   **🛡️ Anti-Loop Architecture:** Uses strict JSON schema enforcement to prevent LLM hallucinations and infinite loops.
    
-   **⚡ Batch Mode:** Capable of processing 1-5 jobs in a single run with intelligent rate-limiting delays to prevent API bans.
    

----------

## 🏗️ System Architecture

CareerFlow utilizes **CrewAI** to orchestrate three specialized agents that communicate via structured JSON.


### 1. The Squad 
| Agent | Role | Tools | Output |
 | :--- | :--- | :--- | :--- | 
 | **Scout** | Job Data Miner | DuckDuckGo Search | JSON Object (Company, Role, Email, URL) | 
 | **Profiler** | Career Strategist | PDF Reader (PyPDF) | JSON Object (Status, Match Score, Hook Sentence) | 
 | **Writer** | Ghostwriter | Gmail API (Drafts) | Gmail Draft ID |
 | **Monitor** | Inbox Watcher | Gmail API (Read-Only) | Alerts & Interview Invites |

### 2. The Tech Stack

-   **LLM Engine:** Google Gemini 2.5 Flash (via LangChain).
    
-   **Orchestration:** CrewAI.
    
-   **Frontend:** Streamlit (Cyber-Professional Dashboard).
    
-   **Authentication:** OAuth 2.0 (Google Cloud).
    

----------

## 🛠️ Installation & Setup

### Prerequisites

-   Python 3.10 or higher.
    
-   A Google Cloud Project with **Gmail API** enabled.
    
-   A Google Gemini API Key.
    

### Step 1: Clone the Repository

Bash

```
git clone https://github.com/aakifsaf/careerflow.git
cd careerflow

```

### Step 2: Install Dependencies

Bash

```
pip install -r requirements.txt

```

### Step 3: Configure Environment

Create a `.env` file in the root directory:

Ini, TOML

```
GOOGLE_API_KEY=your_gemini_api_key_here

```

### Step 4: Google OAuth Setup

1.  Go to [Google Cloud Console](https://console.cloud.google.com/?authuser=1).
    
2.  Enable **Gmail API**.
    
3.  Create OAuth 2.0 Credentials (Desktop App) and download the JSON file.
    
4.  Rename it to `credentials.json` and place it in the project root.
    
5.  **Important:** Add your email as a "Test User" in the OAuth Consent Screen.
    

### Step 5: Add Your Resume

Place your PDF resume in the root folder and name it exactly:

resume.pdf

----------

## 🚀 Usage

### 1. Authenticate (One-Time Setup)

Run this script to log in to your Google Account. This generates a `token.json` file for the agents to use.

Bash

```
python auth.py

```

### 2. Launch the Command Center

Start the Streamlit Dashboard:

Bash

```
streamlit run app.py

```

### 3. Deploy Agents (Tab 1: Run Agents)

1. Enter your target role (e.g., `Junior Python Developer`).

2. Select Batch Size (1-5 jobs).

3. Click **🚀 DEPLOY SQUAD**.

### 4. Monitor Inbox (Tab 2: Inbox Watcher)

1. Switch to the "Inbox Monitor" tab.

2. Click **🔄 Scan for Interviews**.

3. The agent will list any emails containing "Interview", "Schedule", or "Assignment".
    

----------

## 📂 Project Structure

```
CareerFlow/
├── .env                 # API Keys (Excluded from Git)
├── app.py               # Streamlit Dashboard (UI)
├── auth.py              # Gmail Authentication Script
├── credentials.json     # Google Cloud Credentials (Excluded from Git)
├── main.py              # Core Agent Definitions & Tools
├── requirements.txt     # Python Dependencies
├── resume.pdf           # User's Resume
└── token.json           # Cached Auth Token (Generated automatically)

```

----------


## 🔮 Future Roadmap

-   [ ] **LinkedIn Integration:** Using browser automation (Selenium) to fetch profiles.
    
-   [ ] **Cover Letter Generator:** Generating full PDF cover letters, not just emails.
    
-   [ ] **Database History:** Storing applied jobs in PostgreSQL/Supabase to prevent duplicate applications over long periods.
    

----------

## 📄 License

MIT License.

----------

_Built with ❤️ by Aakif S
