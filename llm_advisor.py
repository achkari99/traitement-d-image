import json
import os
import urllib.error
import urllib.request
from datetime import date


def _fallback_advice(product_name: str, status: str) -> str:
    product = product_name or "this product"
    if status == "ALERTE_GASPILLAGE":
        return (
            f"{product}: consume today. "
            "Quick recipe 1: 10-minute stir-fry with vegetables and spices. "
            "Quick recipe 2: omelet or hot sandwich using this product."
        )
    if status == "PERIME_ANOMALIE":
        return (
            f"{product}: do not consume. Potential food safety risk. "
            "Follow local sorting rules to recycle the packaging."
        )
    return f"{product}: no urgent action needed, still valid."


def _simplify_output(text: str, max_lines: int = 3, max_chars: int = 220) -> str:
    cleaned = " ".join((text or "").replace("\r", "\n").split())
    cleaned = cleaned.replace("**", "").replace("*", "")
    cleaned = cleaned.replace("- ", "").replace("•", "")
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "."

    parts = [p.strip() for p in cleaned.split(".") if p.strip()]
    if not parts:
        return ""
    compact = ". ".join(parts[:max_lines]).strip()
    return compact + ("." if not compact.endswith(".") else "")


def _build_prompt(product_name: str, status: str, expiry: date, today: date) -> str:
    return (
        "You are a food and safety assistant for anti-waste decisions.\n"
        f"Product: {product_name or 'Unknown'}\n"
        f"Expiry date: {expiry.isoformat()}\n"
        f"Today: {today.isoformat()}\n"
        f"Status: {status}\n"
        "Rules:\n"
        "- Reply in very simple English, no markdown, no lists.\n"
        "- Maximum 3 short sentences.\n"
        "- If ALERTE_GASPILLAGE: give 1 immediate action + 2 very quick recipe ideas.\n"
        "- If PERIME_ANOMALIE: say 'do not consume' + 1 recycling/sorting instruction."
    )


def generate_advice(
    product_name: str,
    status: str,
    expiry_date: date,
    today: date,
    model: str = "gpt-oss:20b",
) -> str:
    if status not in {"ALERTE_GASPILLAGE", "PERIME_ANOMALIE"}:
        return _fallback_advice(product_name, status)

    prompt = _build_prompt(product_name, status, expiry_date, today)
    api_key = os.getenv("OLLAMA_API_KEY")
    if not api_key:
        return _fallback_advice(product_name, status)

    api_base = os.getenv("OLLAMA_API_BASE", "https://ollama.com/api").rstrip("/")
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.5},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base}/generate",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
        text = (parsed.get("response") or "").strip()
        text = _simplify_output(text)
        return text if text else _fallback_advice(product_name, status)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return _fallback_advice(product_name, status)
