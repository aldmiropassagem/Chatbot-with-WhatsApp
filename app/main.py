import os
import json
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from joblib import load
from pathlib import Path
from datetime import datetime

load_dotenv()
app = FastAPI()

VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
GRAPH_URL = os.getenv("WHATSAPP_API_URL")

MODEL = load("models/intent_classifier.joblib")
KB = pd.read_csv("data/base_conhecimento.csv").set_index("intent")["resposta"].to_dict()
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)
CONV_LOG = LOGS_DIR / "conversas.csv"

def send_whatsapp(to, text):
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": text}
    }
    r = requests.post(GRAPH_URL, headers=headers, json=payload)
    r.raise_for_status()
    return r.json()

@app.get("/webhook")
async def verify(mode: str = None, challenge: str = None, token: str = None):
    if mode == "subscribe" and token == VERIFY_TOKEN:
        return int(challenge)
    return {"status": "error"}

@app.post("/webhook")
async def incoming(req: Request):
    t0 = time.time()
    body = await req.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        messages = entry.get("messages", [])
        if not messages:
            return {"status": "ok"}
        msg = messages[0]
        from_ = msg["from"]
        txt = msg.get("text", {}).get("body", "")
        # Inferência
        intent = MODEL.predict([txt])[0]
        resposta = KB.get(intent, None)
        used_fallback = False
        if resposta is None:
            resposta = "Desculpe, não entendi. Pode reformular ou aguardar um atendente?"
            used_fallback = True
        # Envio
        send_whatsapp(from_, resposta)
        # Logs
        latency_ms = int((time.time() - t0) * 1000)
        row = {
            "timestamp": datetime.utcnow().isoformat(),
            "from": from_,
            "text": txt,
            "intent": intent,
            "fallback": used_fallback,
            "latency_ms": latency_ms
        }
        if CONV_LOG.exists():
            pd.concat([pd.read_csv(CONV_LOG), pd.DataFrame([row])]) \
              .to_csv(CONV_LOG, index=False)
        else:
            pd.DataFrame([row]).to_csv(CONV_LOG, index=False)
    except Exception as e:
        # Em produção, registrar erro detalhado
        pass
    return {"status": "ok"}
