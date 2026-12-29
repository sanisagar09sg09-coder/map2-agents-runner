import os
from flask import Flask, request, jsonify
import requests

app = Flask(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
RUNNER_TOKEN = os.getenv("RUNNER_TOKEN", "")

def call_llm(system_prompt: str, user_payload: str) -> str:
    if not GROQ_API_KEY:
        return "GROQ_API_KEY missing"
    res = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            "temperature": 0.3,
        },
        timeout=30,
    )
    res.raise_for_status()
    return res.json()["choices"][0]["message"]["content"]

@app.get("/")
def health():
    return jsonify({"status": "ok", "runner": "MAP2_20_agents"})

@app.post("/run/<agent_name>")
def run_agent(agent_name):
    if RUNNER_TOKEN and request.headers.get("X-Runner-Token") != RUNNER_TOKEN:
        return jsonify({"error": "unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    prompts = {
        "01_sales_lead_finder": "Find and structure B2B/local sales leads from the given niche and location.",
        "03_sales_lead_qualifier": "Qualify the lead (budget, urgency, fit) and return a short score + next step.",
        "02_sales_whatsapp_replier": "Write a concise, polite WhatsApp reply in Hinglish/English.",
    }
    system_prompt = prompts.get(agent_name, "Execute the requested sales/operations task clearly.")
    output = call_llm(system_prompt, str(data))
    return jsonify({"agent": agent_name, "result": output})
