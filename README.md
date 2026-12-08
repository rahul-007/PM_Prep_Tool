# 🚀 PM Job Prep Assistant

A lightweight, AI-powered Interview Prep Tool for aspiring and practicing Product Managers. It gives structured feedback on resumes and interview answers, and simulates mock interviews, without relying on expensive coaching.

👉 **Live demo**: https://pmpreptool-4udmmdmxcebfx6yn7nh9hs.streamlit.app/

---

## 🎯 Problem Statement

Preparing for Product Manager interviews is:

- **Unstructured**: Candidates rarely know which frameworks (STAR, CIRCLES, AARM) to use or how their answers will be scored.
- **Expensive**: Mock interviews and resume reviews from coaches are often out of reach.
- **Hard to get feedback on**: Self-practice gives no objective evaluation, and peers may not know PM-specific standards.
- **Not level-aware**: Expectations for a Fresher differ greatly from those for a Director, but most resources treat them the same.

**This app solves these by** providing on-demand, role-level-aware AI feedback on resumes, answers, and mock interviews.

## 👥 Target Users

- **Freshers** aspiring to enter product management.
- **Practicing PMs** preparing for PM, Sr. PM, or Director-level interviews.
- **Career switchers** who want to understand how their profile maps to PM roles.
- Anyone who wants structured feedback on resumes or interview answers at no coaching cost.

## ✨ Features

### 1. 📄 Resume Optimizer (Resume Module)
Input a Job Description and your Resume. The app will:
1. Summarize the JD (max 500 words) focusing on responsibilities, hard skills, tools, and soft skills.
2. Extract structured elements from your resume: core skills, achievements (with metrics), tools, and certifications.
3. Produce an **ATS Evaluation Report**: ATS score (0–100), missing keywords/skills, phrasing/formatting suggestions, and benchmark insights versus successful PM resumes.

### 2. 🎯 Interview Practice (Interview Prep Module)
Enter an interview question and choose one of two modes:
- **"I know the answer"**: Submit your answer and receive a score (0–10) and detailed feedback for each role level (Fresher, PM, Sr. PM, Director), plus an ideal answer using frameworks.
- **"Show ideal answers"**: See model answers across all four role levels and an explanation of why the focus differs by level.

Supported frameworks: **STAR**, **CIRCLES**, and **AARM**.

### 3. 🗣️ Mock Interview (Lite)
- A conversational AI interviewer that asks one question or follow-up at a time.
- Tracks coverage of: Execution/Problem Solving, Metrics & Data, Product Design & UX, Strategy & Roadmap, and Behavioral/Leadership.
- Gives brief constructive feedback on weak answers.
- Generates a **Final Report** (strengths, areas for improvement, role-fit for Fresher/PM/Sr. PM/Director), either automatically when coverage is complete or on demand via a button.
- Conversation history is kept per browser session.

### 4. 📡 Optional LangSmith Monitoring
If `LANGSMITH_API_KEY` is set, all LLM calls are traced to LangSmith under the project **"PM Interview Prep"**.

## 🏗️ Architecture

```mermaid
flowchart TD
    User["👤 User (Browser)"] -->|Interacts via UI| UI["Streamlit UI<br/>app.py"]

    subgraph App["PM Job Prep Assistant (Python)"]
        UI --> Nav{"Sidebar Module<br/>Selection"}
        Nav -->|Resume Module| R["Resume Optimizer<br/>JD summary → resume extract → ATS evaluation"]
        Nav -->|Interview Prep| I["Interview Practice<br/>Feedback or ideal answers"]
        Nav -->|Mock Interview| M["Mock Interview<br/>Chat history in st.session_state"]
        R --> LLM["ChatGroq LLM Client<br/>(langchain-groq)"]
        I --> LLM
        M --> LLM
        M -->|Final report| LLM
    end

    Env[".env file<br/>GROQ_API_KEY, LANGSMITH_API_KEY"] -->|load_dotenv| App
    LLM -->|HTTPS API call| Groq["Groq Cloud<br/>model: openai/gpt-oss-120b"]
    LLM -.->|Tracing if key set| LS["LangSmith<br/>Project: PM Interview Prep"]
```

**Flow summary**
1. The user selects a module in the Streamlit sidebar.
2. The app builds a prompt from user inputs (and chat history for the mock interview).
3. The prompt is sent to Groq's hosted model through `ChatGroq`.
4. The response is rendered back in the UI.
5. If LangSmith is configured, each call is traced for monitoring and debugging.

The app is a single-file, stateless-per-request design. The only persisted state is in-memory Streamlit session state for the mock interview.

## 🧰 Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python 3 | Core application language |
| UI | [Streamlit](https://streamlit.io/) | Web UI, sidebar navigation, forms, session state |
| LLM Provider | [Groq](https://groq.com/) | Fast hosted inference |
| LLM Model | `openai/gpt-oss-120b` | Used for all evaluations and conversations |
| LLM Integration | [LangChain](https://www.langchain.com/) + `langchain-groq` | `ChatGroq` client and chat message types |
| Observability | [LangSmith](https://smith.langchain.com/) | Optional tracing of LLM calls |
| Config | `python-dotenv` | Loads API keys from `.env` |

**Dependencies** (`requirements.txt`): `streamlit`, `langchain`, `langchain-core` (via LangChain), `langchain-groq`, `langchain-community`, `langchain-google-genai`, `langsmith`, `reportlab`, `python-dotenv`.

> Note: `langchain-google-genai` and `reportlab` are listed in `requirements.txt` but are not used by `app.py`.

## 📁 Project Structure

```
PM_Prep_Tool/
├── app.py              # Streamlit app: all modules, prompts, and LLM calls
├── requirements.txt    # Python dependencies
├── .env                # Your API keys (not committed; create it yourself)
├── LICENSE             # License
└── README.md           # This file
```

## ⚙️ Configuration

The app reads these environment variables from a `.env` file in the project root:

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | API key from the Groq console. The app stops with an error if missing. |
| `LANGSMITH_API_KEY` | No | Enables LangSmith tracing when set. |

Example `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here   # optional
```

Get keys:
- Groq: https://console.groq.com/keys
- LangSmith: https://smith.langchain.com/ (Settings → API Keys)

## 🖥️ Run Locally

### Prerequisites
- Python 3.9 or newer (3.10+ recommended)
- `pip` and `venv`
- Git
- A Groq API key (free tier available)
- (Optional) A LangSmith API key

### Steps

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/PM_Prep_Tool.git
cd PM_Prep_Tool
```

**2. Create and activate a virtual environment**

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Create the `.env` file**

In the project root, create a file named `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here
```

Remove the `LANGSMITH_API_KEY` line if you don't want tracing.

**5. Run the app**

```bash
streamlit run app.py
```

**6. Open the app**

Streamlit prints a local URL, usually http://localhost:8501. Open it in your browser.

**7. Use it**
- Pick a module from the sidebar.
- Resume Module: paste a JD and resume, then click **Analyze Resume**.
- Interview Prep: enter a question, choose a mode, then click the button.
- Mock Interview: type your answers, click **Submit Answer**, and use **Generate Final Report Now** when you're ready.

### Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY is missing` error in the app | Check that `.env` is in the project root and contains `GROQ_API_KEY=...` with no quotes or spaces around `=`. Restart the app. |
| `ModuleNotFoundError` | Activate the virtual environment and re-run `pip install -r requirements.txt`. |
| `streamlit: command not found` | Activate the virtual environment first, or run `python -m streamlit run app.py`. |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502`. |
| Authentication error from Groq | Verify the key is valid and active in the Groq console. |

## 🤝 Contributing

This project is open source. Feel free to fork it, improve the prompts, add modules, or open a pull request.

## 📄 License

See the [LICENSE](LICENSE) file.

## 💬 Why I Built This

I want to give back to the community. Preparing for PM interviews can be stressful, expensive, and often inaccessible, so the app and codebase are open-sourced for anyone to use, improve, and build on.
