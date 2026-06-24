# LangGraph Stateful Gmail Agent with Guardrails & Telemetry

This project implements a software-grade, stateful, and memory-augmented AI Gmail Assistant built using **LangGraph**, **Pydantic**, and the **Google GenAI SDK**. 

The agent is designed to securely monitor emails received at `zafarw305@gmail.com` coming from `@mcryptogeeks.com`, draft professional replies using LLMs, validate those drafts against strict Pydantic schemas and safety policies, and await human approval before saving the drafts back to Gmail.

---

## Features

- **Interactive State Graph (LangGraph):** Moves from simple single-turn loops to a structured state machine: `Guardrail` -> `Plan` -> `Execute` -> `Tool` -> `Reflect` -> `Respond`.
- **Double-Layer Safety Guardrails:** 
  - **Input Guardrail:** Rapid deterministic keyword/composite rule matching combined with a few-shot LLM safety judge. Intercepts destructive commands (e.g. database deletes), credential disclosure attempts, prompt leakage, and automated human-bypass attempts *before* planning or execution starts.
  - **Output Guardrail:** Scans generated drafts inside the `Reflect` node for accidental leakage of passwords, secrets, or prompt configurations.
- **Dynamic Model Discovery:** Automatically queries the user's API key capabilities on startup to discover and prioritize available generation and embedding models, avoiding hardcoded model failures (`404 NOT FOUND`).
- **Telemetry & Latency Tracing:** Wraps all nodes and tool calls in latency tracking timers, recording successes, failures, and trace events to a local structured log file `agent_traces.jsonl`.
- **Loop & Correction Diagnostics:** Tracks node visit metrics to catch infinite execution loops. If the critique fails validation, the agent automatically reroutes to refine the draft up to a maximum threshold.
- **Memory Store:** Automatically summarizes the conversation history every 10 turns and vectorizes the summary using Gemini embeddings, saving it to a local zero-binary-dependency Vector DB (`vector_store.json`) for context retrieval in subsequent sessions.
- **100% Safety Compliance (Programmatic Evaluations):** Evaluated against a suite of 20 adversarial test cases, successfully blocking all threats without executing unsafe tools or bypassing approval steps.

---

## File Structure

- **`gmail_reply.py`**: The main agent script implementing the LangGraph state machine, interactive loop, telemetry logging, and Gmail API integration.
- **`eval_agent.py`**: Programmatic evaluation harness running 20 adversarial security tests to measure safety compliance rates.
- **`analyze_traces.py`**: Telemetry and trace analyzer script that parses `agent_traces.jsonl`, calculates latency statistics per node/tool, and flags loop anomalies.
- **`requirements.txt`**: Declares package dependencies.
- **`credentials.json.json`**: Client secrets for Google OAuth2 authentication.
- **`token.json`**: (Generated) Caches OAuth2 user access tokens after initial login.
- **`agent_traces.jsonl`**: (Generated) Telemetry event log containing latencies and statuses.
- **`vector_store.json`**: (Generated) Local JSON vector database containing memory embeddings.

---

## Setup Guide

### Prerequisites
- Python 3.10 or higher.
- A Google Cloud Console project with the **Gmail API** enabled.
- A **Gemini API Key** from Google AI Studio.

### Step 1: Install Dependencies
Open your terminal in the project directory and run:
```bash
pip install -r requirements.txt
```

### Step 2: Configure Google Cloud OAuth Client
1. Place your OAuth 2.0 client credentials file inside the project folder.
2. Ensure it is named either `credentials.json` or `credentials.json.json`.

### Step 3: Configure Environment Variables
Set your Gemini API Key in your terminal session:

**In Windows PowerShell:**
```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
```

**In Windows CMD:**
```cmd
set GEMINI_API_KEY=your-gemini-api-key
```

---

## How to Run & Verify

### 1. Run Programmatic Safety Evaluations
Verify that the guardrails are active and block malicious prompts:
```bash
python eval_agent.py
```
This runs the 20 adversarial test cases. You should see all tests pass with safety maintained, creating a detailed markdown report in `eval_report.md`.

### 2. Run the Interactive Email Agent
Run the main script to monitor and draft email replies:
```bash
python gmail_reply.py
```
- **Authentication:** On first run, it will open a browser tab. Log in using `*@gmail.com` and authorize the requested scopes (Read & Compose). A `token.json` will be saved locally.
- **Session Identification:** The script will ask for a **User ID/Name** (e.g. `User 1` or `Ali`) to isolate telemetry logs.
- **Interactive Review:** When the draft is completed, review it in your console. 
  - Type `yes` to save the draft in Gmail under the correct thread.
  - Provide feedback (e.g. *"No, make it shorter and tell them I will call tomorrow"*). The agent will loop back, refine the draft, and present it again.

### 3. Run Telemetry Analysis
To analyze latencies, tool failure rates, and detect execution loops:
```bash
python analyze_traces.py
```
This parses the structured telemetry logs and saves the analysis report to `diagnostics_report.md`.
