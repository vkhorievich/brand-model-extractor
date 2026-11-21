import os
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from src.evaluate import EncoderExtractor

os.environ.setdefault("HF_HOME", r"D:\hf_cache")

CHECKPOINT_PATH = os.getenv("MODEL_CHECKPOINT_PATH", "artifacts/encoder_model/checkpoint.pt")
MAX_LEN = int(os.getenv("MODEL_MAX_LEN", "64"))

model_state: dict = {}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Текст отзыва на русском языке")


class PredictResponse(BaseModel):
    brand: str
    model: str
    brand_confidence: float = Field(..., ge=0.0, le=1.0)
    model_confidence: float = Field(..., ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    checkpoint_path: str
    device: str


def _predict_single(text: str) -> PredictResponse:
    if not model_state.get("loaded"):
        raise HTTPException(status_code=503, detail="Модель не загружена")

    model: EncoderExtractor = model_state["model"]
    tokenizer = model_state["tokenizer"]
    brands: list[str] = model_state["brands"]
    models: list[str] = model_state["models"]
    device: torch.device = model_state["device"]

    tokens = tokenizer.tokenize(text)
    max_body_len = max(1, MAX_LEN - 2)
    tokens = tokens[:max_body_len]

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    token_ids = [cls_id] + tokenizer.convert_tokens_to_ids(tokens) + [sep_id]
    attn_mask = [1] * len(token_ids)

    if len(token_ids) < MAX_LEN:
        pad_len = MAX_LEN - len(token_ids)
        token_ids = token_ids + [pad_id] * pad_len
        attn_mask = attn_mask + [0] * pad_len

    input_ids_tensor = torch.tensor([token_ids], dtype=torch.long).to(device)
    mask_tensor = torch.tensor([attn_mask], dtype=torch.long).to(device)

    with torch.no_grad():
        b_logits, m_logits = model(input_ids_tensor, mask_tensor)
        b_probs = torch.softmax(b_logits, dim=-1)[0]
        m_probs = torch.softmax(m_logits, dim=-1)[0]

        b_idx = int(torch.argmax(b_probs).item())
        m_idx = int(torch.argmax(m_probs).item())

    return PredictResponse(
        brand=brands[b_idx],
        model=models[m_idx],
        brand_confidence=round(float(b_probs[b_idx].item()), 4),
        model_confidence=round(float(m_probs[m_idx].item()), 4),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_state["device"] = device
    model_state["loaded"] = False

    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model_name = checkpoint["model_name"]
        brands = checkpoint["brands"]
        models = checkpoint["models"]

        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=r"D:\hf_cache")
        model = EncoderExtractor(model_name, len(brands), len(models)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        model_state["model"] = model
        model_state["tokenizer"] = tokenizer
        model_state["brands"] = brands
        model_state["models"] = models
        model_state["loaded"] = True

    yield
    model_state.clear()


app = FastAPI(
    title="Brand & Model Extractor API",
    description="REST API для извлечения упоминаний бренда и модели товара из отзывов",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok" if model_state.get("loaded") else "degraded",
        model_loaded=bool(model_state.get("loaded")),
        checkpoint_path=CHECKPOINT_PATH,
        device=str(model_state.get("device", "cpu")),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    cleaned = payload.text.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Текст отзыва не должен быть пустым")
    return _predict_single(cleaned)