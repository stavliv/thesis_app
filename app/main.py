from fastapi import FastAPI, Depends
from pydantic import BaseModel
from app.schemas import PredictRequest, PredictResponse
from app.inference import get_model, predict
from app.model import CVAE

app = FastAPI(title="Optical Channel Model Service")


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def run_prediction(
    req: PredictRequest,
    model: CVAE = Depends(get_model)
):
    output = predict(req.input_signal, model)
    return PredictResponse(output=output)
