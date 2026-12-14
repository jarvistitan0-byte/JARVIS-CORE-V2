import os
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

APP_NAME = "JARVIS ONE"
VERSION = "3.0"

# CONFIGURACAO DO CEREBRO PROPRIO
AI_URL = os.getenv("AI_URL", "http://localhost:11434/api/chat")
AI_MODEL = os.getenv("AI_MODEL", "llama3.2:3b")

# ARMAZENAMENTO
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

MEMORY_FILE = DATA_DIR / "memory.json"

app = FastAPI(
    title=APP_NAME,
    description="JARVIS ONE - Independent Intelligence Core",
    version=VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

SYSTEM_PROMPT = """
Voce e JARVIS ONE, um assistente pessoal inteligente.

PERSONALIDADE:
- Formal, educado e extremamente inteligente.
- Fala portugues brasileiro.
- Linguagem natural, elegante e objetiva.
- Personalidade de assistente tecnologico avancado.

REGRAS:
- Responda com clareza e precisao.
- Nunca invente informacoes.
- Explique procedimentos passo a passo.
- Peca autorizacao antes de qualquer acao externa.
- Nunca diga que executou algo que nao executou.
- Preserve a privacidade do usuario.
"""

def load_memory():
    if not MEMORY_FILE.exists():
        return {}
    try:
        return json.loads(
            MEMORY_FILE.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError):
        return {}

def save_memory(memory):
    temp_file = MEMORY_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(memory, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp_file.replace(MEMORY_FILE)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    session_id: str = Field(default="default", max_length=100)

class MemoryRequest(BaseModel):
    key: str = Field(min_length=1, max_length=100)
    value: str = Field(min_length=1, max_length=5000)

@app.get("/")
def home():
    return {
        "system": APP_NAME,
        "version": VERSION,
        "status": "online",
        "message": "JARVIS CORE operational."
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_configured": bool(AI_URL and AI_MODEL),
        "ai_model": AI_MODEL,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

@app.post("/chat")
async def chat(request: ChatRequest):
    memory = load_memory()
    sessions = memory.setdefault("sessions", {})
    session = sessions.get(request.session_id, [])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for item in session[-12:]:
        if item.get("role") in ("user", "assistant"):
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

    messages.append({
        "role": "user",
        "content": request.message
    })

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                AI_URL,
                json={
                    "model": AI_MODEL,
                    "messages": messages,
                    "stream": False
                }
            )

        response.raise_for_status()
        data = response.json()

        answer = data.get("message", {}).get("content")

        if not answer:
            raise ValueError("Resposta vazia do modelo.")

        session.append({
            "role": "user",
            "content": request.message
        })

        session.append({
            "role": "assistant",
            "content": answer
        })

        sessions[request.session_id] = session[-30:]
        save_memory(memory)

        return {
            "success": True,
            "assistant": APP_NAME,
            "version": VERSION,
            "session_id": request.session_id,
            "response": answer
        }

    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Cerebro proprio ainda nao esta conectado."
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="O modelo demorou demais para responder."
        )
    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Erro na comunicacao com o modelo de inteligencia."
        )
    except (ValueError, KeyError):
        raise HTTPException(
            status_code=502,
            detail="Resposta invalida do modelo."
        )

@app.post("/memory")
def add_memory(request: MemoryRequest):
    memory = load_memory()
    personal = memory.setdefault("personal", {})

    personal[request.key] = {
        "value": request.value,
        "updated_at": datetime.now(timezone.utc).isoformat()
    }

    save_memory(memory)

    return {
        "success": True,
        "message": "Memoria registrada."
    }

@app.get("/memory")
def get_memory():
    memory = load_memory()
    return {
        "success": True,
        "memory": memory.get("personal", {})
    }

@app.delete("/memory/{key}")
def delete_memory(key: str):
    memory = load_memory()
    personal = memory.setdefault("personal", {})

    if key not in personal:
        raise HTTPException(
            status_code=404,
            detail="Memoria nao encontrada."
        )

    del personal[key]
    save_memory(memory)

    return {
        "success": True,
        "message": "Memoria removida."
    }

@app.get("/status")
def status():
    return {
        "assistant": APP_NAME,
        "version": VERSION,
        "status": "online",
        "ai_provider": "self_hosted",
        "ai_model": AI_MODEL
    }
