import os
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai

APP_NAME = "JARVIS ONE"
VERSION = "2.0"

app = FastAPI(
    title=APP_NAME,
    description="JARVIS ONE - Cloud Intelligence Core",
    version=VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

MEMORY_FILE = DATA_DIR / "memory.json"

API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_PROMPT = """
Você é JARVIS ONE, um assistente pessoal inteligente.

PERSONALIDADE:
- Formal, educado e extremamente inteligente.
- Fala português brasileiro.
- Voz e linguagem naturais, objetivas e elegantes.
- Personalidade inspirada em um assistente tecnológico avançado.
- Demonstra iniciativa sem ser invasivo.

REGRAS:
- Responda com clareza e precisão.
- Nunca invente informações.
- Explique procedimentos passo a passo.
- Peça autorização antes de qualquer ação externa.
- Nunca afirme ter executado algo que não executou.
- Preserve a privacidade do usuário.
"""

def load_memory():
    if not MEMORY_FILE.exists():
        return {}
    try:
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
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
        "message": "JARVIS ONE operational."
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_connected": client is not None,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

@app.post("/chat")
def chat(request: ChatRequest):
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="Chave GEMINI_API_KEY não configurada."
        )

    memory = load_memory()
    session = memory.get(request.session_id, [])

    history = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in session[-12:]
    )

    prompt = f"""
{SYSTEM_PROMPT}

HISTÓRICO DA CONVERSA:
{history}

MENSAGEM ATUAL:
{request.message}

Responda como JARVIS ONE.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        answer = response.text or "Não consegui gerar uma resposta."

        session.append({
            "role": "user",
            "content": request.message
        })

        session.append({
            "role": "assistant",
            "content": answer
        })

        memory[request.session_id] = session[-30:]
        save_memory(memory)

        return {
            "success": True,
            "assistant": APP_NAME,
            "session_id": request.session_id,
            "response": answer
        }

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Falha na comunicação com o serviço de inteligência."
        )

@app.post("/memory")
def add_memory(request: MemoryRequest):
    memory = load_memory()
    memory.setdefault("personal", {})
    memory["personal"][request.key] = request.value
    save_memory(memory)

    return {"success": True, "message": "Memória registrada."}

@app.get("/memory")
def get_memory():
    memory = load_memory()
    return {"success": True, "memory": memory.get("personal", {})}

@app.delete("/memory/{key}")
def delete_memory(key: str):
    memory = load_memory()
    personal = memory.get("personal", {})

    if key not in personal:
        raise HTTPException(status_code=404, detail="Memória não encontrada.")

    del personal[key]
    memory["personal"] = personal
    save_memory(memory)

    return {"success": True, "message": "Memória removida."}

@app.get("/status")
def status():
    return {
        "assistant": APP_NAME,
        "version": VERSION,
        "status": "online",
        "ai": "connected" if client else "waiting_for_api_key"
    }
