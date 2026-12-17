# EchoFox - Every desk remembers. Every agent wins.
Built for **HackwithHyderabad 4.0** (Theme: AI Agents That Learn Using Hindsight).
EchoFox is a Jarvis-style private AI support co-pilot for call-center desks (System #1-#50) that helps human agents resolve tickets fast and keep the credit.
## Key Features
- **3 Isolated Hindsight Cloud Banks** (`https://api.hindsight.vectorize.io`, `hindsight-client`):
  - `callcenter_hivemind` (shared verified fixes across desks)
  - `cust_{customer_id}` (isolated customer history and frustration level)
  - `agent_{agent_id}` (agent briefing style and preferences)
- **Delta Adaptation Engine**: Keeps the verified root cause from past tickets (e.g., System #9 on Android 14 / App v4.1) and mutates only client-side steps for the new OS/app (e.g., iOS 19 / App v4.8).
- **Before vs. After Demo Toggle**: Switches live between stateless generic AI and 3-bank Hindsight Delta Adaptation.
- **Verified-Only Async Learning**: Retains fixes into `callcenter_hivemind` via FastAPI `BackgroundTasks` only when marked Worked; blocks rejected fixes.
- **Groq Inference with Failover**: Primary `openai/gpt-oss-120b`, automatic fallback to `openai/gpt-oss-20b`.
- **Band AI Desktop + Hindsight MCP**: Config provided in `band_ai_mcp_config.json`.
## Quick Start
1. Install Python 3.12 or 3.13.
2. Create a virtual environment and install dependencies:
       python -m venv .venv
       .venv\Scripts\activate.bat
       pip install -r requirements.txt
3. Copy `.env.example` to `.env` and fill in `HINDSIGHT_API_KEY` and `GROQ_API_KEY`.
4. Start the server:
       python -m uvicorn backend:app --reload --host 0.0.0.0 --port 8000
5. Open `http://127.0.0.1:8000` and click **Seed Demo Data**.
## API Endpoints
- `GET /` - EchoFox dark-mode HUD
- `GET /api/health` - Service and model health check
- `POST /api/seed-demo` - Seeds demo data across all 3 memory banks
- `POST /api/assist` - Stateless vs. 3-bank Delta Adaptation briefing
- `POST /api/feedback` - Verified-only async retention