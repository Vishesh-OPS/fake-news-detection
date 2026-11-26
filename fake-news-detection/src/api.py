"""REST API. Run: uvicorn api:app --app-dir src --reload   then open http://127.0.0.1:8000/docs"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import MODEL_NAMES
from inference import predict

app = FastAPI(title="Fake News Detection API")


class Request(BaseModel):
    text: str
    model: str = "roberta"


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODEL_NAMES)}


@app.post("/predict")
def predict_endpoint(req: Request):
    if req.model not in MODEL_NAMES:
        raise HTTPException(400, f"model must be one of {list(MODEL_NAMES)}")
    if len(req.text.strip()) < 20:
        raise HTTPException(400, "text is too short")
    try:
        return predict(req.text, req.model)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))
