import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import AsyncGroq
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("echofox")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HINDSIGHT_BASE_URL = os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.vectorize.io")
HINDSIGHT_API_KEY = os.getenv("HINDSIGHT_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
PRIMARY_MODEL = os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

HIVEMIND_BANK = "callcenter_hivemind"

# ---------------------------------------------------------------------------
# Clients (Graceful init for Hindsight SDK & Groq)
# ---------------------------------------------------------------------------
groq_client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

try:
    from hindsight_client import Hindsight  # type: ignore

    hindsight_client: Any = (
        Hindsight(base_url=HINDSIGHT_BASE_URL, api_key=HINDSIGHT_API_KEY)
        if HINDSIGHT_API_KEY
        else None
    )
    if hindsight_client:
        logger.info("Hindsight SDK initialized against %s", HINDSIGHT_BASE_URL)
except Exception as exc:
    logger.warning("Hindsight SDK unavailable (%s). Using local demo mirror.", exc)
    hindsight_client = None

# Local in-memory mirror acts as a fast resilience layer if Hindsight network hiccups during demo
_LOCAL_BANKS: Dict[str, List[Dict[str, Any]]] = {}


def _bank_id_customer(customer_id: str) -> str:
    return f"cust_{customer_id.strip().lower()}"


def _bank_id_agent(agent_id: str) -> str:
    return f"agent_{agent_id.strip().lower()}"


# ---------------------------------------------------------------------------
# Hindsight Memory Helpers (Async-safe wrappers)
# ---------------------------------------------------------------------------
async def retain_memory(bank_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
    """Writes a memory into a specific Hindsight bank + local mirror."""
    _LOCAL_BANKS.setdefault(bank_id, []).append(
        {"content": content, "metadata": metadata or {}}
    )
    if not hindsight_client:
        return True

    def _sync_retain() -> None:
        hindsight_client.retain(
            bank_id=bank_id,
            content=content,
            metadata=metadata or {},
        )

    try:
        await asyncio.to_thread(_sync_retain)
        logger.info("Retained memory in bank=%s", bank_id)
        return True
    except Exception as exc:
        logger.error("Hindsight retain failed for %s: %s", bank_id, exc)
        return False


async def recall_memories(bank_id: str, query: str, limit: int = 4) -> List[str]:
    """Recalls relevant memories from a Hindsight bank with local mirror fallback."""
    results: List[str] = []
    if hindsight_client:
        def _sync_recall() -> Any:
            return hindsight_client.recall(bank_id=bank_id, query=query)

        try:
            resp = await asyncio.to_thread(_sync_recall)
            if isinstance(resp, dict):
                items = resp.get("results") or resp.get("memories") or []
            elif hasattr(resp, "results"):
                items = getattr(resp, "results") or []
            elif isinstance(resp, list):
                items = resp
            else:
                items = [str(resp)]

            for item in items[:limit]:
                if isinstance(item, str):
                    results.append(item)
                elif isinstance(item, dict):
                    results.append(item.get("text") or item.get("content") or json.dumps(item))
                elif hasattr(item, "text"):
                    results.append(str(item.text))
                else:
                    results.append(str(item))
        except Exception as exc:
            logger.warning("Hindsight recall failed for %s (%s). Falling back to mirror.", bank_id, exc)

    if not results and bank_id in _LOCAL_BANKS:
        q_tokens = set(re.findall(r"\w+", query.lower()))
        scored = []
        for entry in _LOCAL_BANKS[bank_id]:
            text = entry["content"]
            score = len(q_tokens & set(re.findall(r"\w+", text.lower())))
            scored.append((score, text))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = [t for _, t in scored[:limit]]

    return results


# ---------------------------------------------------------------------------
# Groq Inference with Automatic Fallback & JSON Recovery
# ---------------------------------------------------------------------------
def _extract_json(raw: str) -> Dict[str, Any]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


async def groq_json_completion(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Calls PRIMARY_MODEL and automatically falls back to FALLBACK_MODEL on any error."""
    if not groq_client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured in .env")

    last_err: Optional[Exception] = None
    for model in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            completion = await groq_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content or "{}"
            parsed = _extract_json(content)
            parsed["_model_used"] = model
            return parsed
        except Exception as exc:
            logger.warning("Groq call failed on %s: %s", model, exc)
            last_err = exc
            continue

    raise HTTPException(status_code=502, detail=f"Both Groq models failed: {last_err}")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class AssistRequest(BaseModel):
    system_desk: str = Field(default="System #5")
    agent_id: str = Field(default="rahul")
    customer_id: str = Field(default="ananya")
    issue: str
    environment: str = Field(default="iOS 19 / App v4.8")
    echofox_enabled: bool = Field(default=True)


class FeedbackRequest(BaseModel):
    system_desk: str
    agent_id: str
    customer_id: str
    issue: str
    environment: str
    resolution_summary: str
    steps: List[str]
    worked: bool


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("EchoFox backend starting. Primary=%s Fallback=%s", PRIMARY_MODEL, FALLBACK_MODEL)
    yield


app = FastAPI(title="EchoFox API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_hud():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "hindsight_connected": hindsight_client is not None,
        "groq_configured": groq_client is not None,
        "primary_model": PRIMARY_MODEL,
        "fallback_model": FALLBACK_MODEL,
        "banks_in_mirror": {k: len(v) for k, v in _LOCAL_BANKS.items()},
    }


@app.post("/api/seed-demo")
async def seed_demo():
    """One-click seed for HackwithHyderabad 4.0 live 60-second demo."""
    hivemind_entry = (
        "[VERIFIED FIX | System #9 | 2 months ago] "
        "Issue: Payment gateway hangs at 'Confirming...' after OTP verification. "
        "Environment: Android 14 / App v4.1. "
        "Root Cause: Stale OAuth2 refresh token persisted in encrypted local keystore after silent session expiry; "
        "server returns HTTP 409 token-mismatch which the client UI swallows. "
        "Client Steps (Android 14 / App v4.1): "
        "1) Ask customer to open Android Settings -> Apps -> PayApp -> Storage -> Clear Cache (do NOT clear data). "
        "2) Inside PayApp v4.1 go to Profile -> Security -> Reset Device Session. "
        "3) Force-stop app, reopen, and retry payment with same OTP flow. "
        "Verified Resolution Time: 95 seconds."
    )

    customer_entry = (
        "Customer: Ananya Rao (ID: ananya). Tier: Priority. "
        "Prior History: 2 weeks ago called System #14 about a duplicate UPI hold; waited 14 minutes on hold "
        "and had to repeat her phone number twice. "
        "Frustration Level: High (7/10) — explicitly dislikes repeating device details or basic restart scripts. "
        "Device On File: Recently upgraded from Android 14 to iPhone (iOS 19 / App v4.8)."
    )

    agent_entry = (
        "Agent: Rahul (ID: rahul, System #5). "
        "Briefing Style Preference: Ultra-concise bullet points, lead with Root Cause in 1 line, "
        "give an exact empathy opener tailored to customer mood, bold UI tap paths. No fluff."
    )

    results = await asyncio.gather(
        retain_memory(
            HIVEMIND_BANK,
            hivemind_entry,
            {"source_desk": "System #9", "env": "Android 14 / App v4.1", "verified": True},
        ),
        retain_memory(
            _bank_id_customer("ananya"),
            customer_entry,
            {"customer_id": "ananya", "frustration": "high"},
        ),
        retain_memory(
            _bank_id_agent("rahul"),
            agent_entry,
            {"agent_id": "rahul", "desk": "System #5"},
        ),
    )

    return {
        "seeded": True,
        "hindsight_writes_ok": all(results),
        "banks_seeded": [HIVEMIND_BANK, _bank_id_customer("ananya"), _bank_id_agent("rahul")],
    }


@app.post("/api/assist")
async def assist(req: AssistRequest):
    """Dual-mode endpoint: EchoFox OFF (Stateless) vs. EchoFox ON (3-Bank + Delta Adaptation)."""
    if not req.echofox_enabled:
        system_prompt = (
            "You are a generic stateless customer support AI with NO memory of past tickets, "
            "no customer history, and no agent preferences. Respond ONLY with valid JSON matching this schema:\n"
            "{\n"
            '  "mode": "STATELESS",\n'
            '  "briefing": "short generic intro",\n'
            '  "empathy_opener": "generic greeting asking customer to explain again",\n'
            '  "root_cause": "generic guess",\n'
            '  "delta_detected": null,\n'
            '  "steps": ["step 1", "step 2", "step 3", "step 4"],\n'
            '  "source_desk": null\n'
            "}"
        )
        user_prompt = (
            f"Customer issue: {req.issue}\n"
            f"Device/App environment: {req.environment}\n"
            "Give generic troubleshooting advice."
        )
        data = await groq_json_completion(system_prompt, user_prompt)
        data["mode"] = "STATELESS"
        data["memory_banks_consulted"] = []
        return data

    # EchoFox ON: Recall all 3 isolated Hindsight banks concurrently
    cust_bank = _bank_id_customer(req.customer_id)
    agent_bank = _bank_id_agent(req.agent_id)

    hivemind_ctx, cust_ctx, agent_ctx = await asyncio.gather(
        recall_memories(HIVEMIND_BANK, f"{req.issue} {req.environment}", limit=3),
        recall_memories(cust_bank, f"{req.customer_id} frustration history device", limit=3),
        recall_memories(agent_bank, f"{req.agent_id} briefing style preference", limit=2),
    )

    system_prompt = (
        "You are EchoFox, a Jarvis-style private AI co-pilot sitting on a call-center workstation. "
        "Your job is to make the HUMAN employee win fast and get the credit. "
        "Use the 3 isolated Hindsight memory banks below to perform DELTA ADAPTATION:\n"
        "- Keep the verified core root-cause fix from the past ticket.\n"
        "- Detect the exact environment delta between the historical ticket and today's ticket.\n"
        "- Mutate ONLY the client-side UI steps so they accurately fit today's OS/App version.\n"
        "- Match the agent's preferred briefing style and respect the customer's frustration history.\n"
        "Respond ONLY with valid JSON matching this exact schema:\n"
        "{\n"
        '  "mode": "ECHOFOX_HINDSIGHT",\n'
        '  "source_desk": "e.g. System #9 (2 months ago)",\n'
        '  "briefing": "1-sentence executive briefing in agent preferred style",\n'
        '  "empathy_opener": "exact 1-2 sentence line the agent should say right now",\n'
        '  "root_cause": "concise root cause carried over from verified fix",\n'
        '  "delta_detected": {\n'
        '    "previous_env": "e.g. Android 14 / App v4.1",\n'
        '    "current_env": "e.g. iOS 19 / App v4.8",\n'
        '    "what_changed": "short description of the exact client-side mutation"\n'
        "  },\n"
        '  "steps": ["adapted step 1", "adapted step 2", "adapted step 3"],\n'
        '  "confidence": 0.94\n'
        "}"
    )

    user_prompt = (
        f"CURRENT DESK: {req.system_desk} | AGENT: {req.agent_id} | CUSTOMER: {req.customer_id}\n"
        f"CURRENT ENVIRONMENT: {req.environment}\n"
        f"CURRENT ISSUE: {req.issue}\n\n"
        f"--- BANK 1: {HIVEMIND_BANK} (Shared Verified Fixes) ---\n"
        + ("\n".join(hivemind_ctx) if hivemind_ctx else "No matching verified fixes yet.")
        + f"\n\n--- BANK 2: {cust_bank} (Isolated Customer History) ---\n"
        + ("\n".join(cust_ctx) if cust_ctx else "No prior customer history.")
        + f"\n\n--- BANK 3: {agent_bank} (Agent Preferences) ---\n"
        + ("\n".join(agent_ctx) if agent_ctx else "Standard concise style.")
    )

    data = await groq_json_completion(system_prompt, user_prompt)
    data["mode"] = "ECHOFOX_HINDSIGHT"
    data["memory_banks_consulted"] = [HIVEMIND_BANK, cust_bank, agent_bank]
    data["recalled_snippets"] = {
        "hivemind": hivemind_ctx,
        "customer": cust_ctx,
        "agent": agent_ctx,
    }
    return data


@app.post("/api/feedback")
async def submit_feedback(req: FeedbackRequest, background_tasks: BackgroundTasks):
    """Verified-Only Learning: ONLY retains into callcenter_hivemind if worked == True."""
    if not req.worked:
        logger.info("Fix rejected by %s on %s — blocked from %s", req.agent_id, req.system_desk, HIVEMIND_BANK)
        return {
            "status": "rejected",
            "retained": False,
            "message": "Blocked from HiveMind so bad fixes never pollute shared memory.",
        }

    verified_record = (
        f"[VERIFIED FIX | {req.system_desk} | Agent {req.agent_id}] "
        f"Issue: {req.issue}. Environment: {req.environment}. "
        f"Resolution: {req.resolution_summary}. "
        f"Steps: {' | '.join(req.steps)}"
    )

    background_tasks.add_task(
        retain_memory,
        HIVEMIND_BANK,
        verified_record,
        {"source_desk": req.system_desk, "env": req.environment, "verified": True},
    )

    background_tasks.add_task(
        retain_memory,
        _bank_id_customer(req.customer_id),
        f"Resolved on {req.system_desk} ({req.environment}): {req.issue} -> {req.resolution_summary}",
        {"customer_id": req.customer_id, "verified": True},
    )

    return {
        "status": "queued",
        "retained": True,
        "message": f"Verified fix queued asynchronously into {HIVEMIND_BANK} and cust_{req.customer_id}.",
    }