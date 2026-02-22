import argparse
import os
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from date_logic import classify_expiry
from llm_advisor import generate_advice
from ocr_pipeline import extract_text_and_expiry

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
STUDIO_FILE = BASE_DIR / "index_studio.html"
DATASET_DIR = BASE_DIR / "food images"
DEFAULT_DESIGN_ENV = "EXPIRYGUARD_DEFAULT_DESIGN"
DESIGN_FILES = {
    "classic": INDEX_FILE,
    "studio": STUDIO_FILE,
}
DESIGN_ALIASES = {
    "classic": "classic",
    "default": "classic",
    "1": "classic",
    "studio": "studio",
    "new": "studio",
    "2": "studio",
}

app = FastAPI(title="ExpiryGuard API")
app.state.default_design = "classic"

if DATASET_DIR.exists() and DATASET_DIR.is_dir():
    app.mount("/food-images", StaticFiles(directory=str(DATASET_DIR)), name="food-images")


class DatasetAnalyzeRequest(BaseModel):
    image_name: str
    product_name: str = "Unknown product"
    engine: str = "easyocr"
    prefer_gpu: bool = True


def _decode_image_bytes(content: bytes):
    np_buffer = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    return image


def _resolve_design_name(design_name: str) -> str:
    key = (design_name or "").strip().lower()
    return DESIGN_ALIASES.get(key, "")


def _set_default_design(design_name: str) -> str:
    resolved = _resolve_design_name(design_name)
    if not resolved:
        return ""
    os.environ[DEFAULT_DESIGN_ENV] = resolved
    app.state.default_design = resolved
    return resolved


def _build_response(result: dict, product_name: str):
    expiry_iso = result.get("expiry_date")
    payload = {
        "ocr_text": result.get("full_text", ""),
        "ocr_lines": result.get("text_lines", []),
        "expiry_date": expiry_iso,
        "status": "NOT_FOUND",
        "days_to_expiry": None,
        "message": "No expiry date detected.",
        "advice": "No usable date was detected.",
    }

    if not expiry_iso:
        return payload

    expiry_date = date.fromisoformat(expiry_iso)
    classification = classify_expiry(expiry_date)
    advice = generate_advice(
        product_name=product_name,
        status=classification.status,
        expiry_date=expiry_date,
        today=date.today(),
    )
    payload.update(
        {
            "status": classification.status,
            "days_to_expiry": classification.days_to_expiry,
            "message": classification.message,
            "advice": advice,
        }
    )
    return payload


def _analyze_image(image, product_name: str, engine: str, prefer_gpu: bool):
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image.")
    try:
        result = extract_text_and_expiry(image, engine=engine, prefer_gpu=prefer_gpu)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR error: {exc}")
    return _build_response(result, product_name)


def _safe_dataset_path(image_name: str) -> Path:
    if not DATASET_DIR.exists():
        raise HTTPException(
            status_code=404,
            detail="Dataset folder not found. Expected folder: 'food images'.",
        )
    candidate = (DATASET_DIR / image_name).resolve()
    if DATASET_DIR.resolve() not in candidate.parents and candidate != DATASET_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid image path.")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {image_name}")
    return candidate


@app.get("/")
def index():
    selected = app.state.default_design or "classic"
    target_file = DESIGN_FILES.get(selected, INDEX_FILE)
    if not target_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend file not found for design '{selected}'.",
        )
    return FileResponse(target_file)


@app.get("/ui/{design_name}")
def ui_by_design(design_name: str):
    selected = _resolve_design_name(design_name)
    if not selected:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown design '{design_name}'. Use one of: classic, studio.",
        )
    target_file = DESIGN_FILES[selected]
    if not target_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend file not found for design '{selected}'.",
        )
    return FileResponse(target_file)


@app.get("/api/ui-config")
def ui_config():
    return {
        "default_design": app.state.default_design,
        "available_designs": sorted(DESIGN_FILES.keys()),
    }


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/analyze-dataset")
def analyze_dataset(payload: DatasetAnalyzeRequest):
    path = _safe_dataset_path(payload.image_name)
    image = cv2.imread(str(path))
    return _analyze_image(image, payload.product_name, payload.engine, payload.prefer_gpu)


@app.post("/api/analyze-upload")
async def analyze_upload(
    file: UploadFile = File(...),
    product_name: str = "Unknown product",
    engine: str = "easyocr",
    prefer_gpu: bool = True,
):
    content = await file.read()
    image = _decode_image_bytes(content)
    return _analyze_image(image, product_name, engine, prefer_gpu)


def parse_args():
    parser = argparse.ArgumentParser(description="Run ExpiryGuard API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000).")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development.",
    )
    parser.add_argument(
        "--design",
        default=os.getenv(DEFAULT_DESIGN_ENV, "classic"),
        help="Default frontend design at '/': classic or studio.",
    )
    return parser.parse_args()


startup_design = os.getenv(DEFAULT_DESIGN_ENV, "classic")
if not _set_default_design(startup_design):
    _set_default_design("classic")


if __name__ == "__main__":
    import uvicorn

    args = parse_args()
    resolved = _set_default_design(args.design)
    if not resolved:
        valid = ", ".join(sorted(DESIGN_FILES.keys()))
        raise ValueError(f"Invalid design '{args.design}'. Choose one of: {valid}.")
    uvicorn.run("api_server:app", host=args.host, port=args.port, reload=args.reload)
