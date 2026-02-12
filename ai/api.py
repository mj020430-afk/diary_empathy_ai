
# api.py
from fastapi import FastAPI
from pydantic import BaseModel
from ai_service import analyze_diary

app = FastAPI()

class AnalyzeReq(BaseModel):
    text: str

@app.post("/ai/analyze")
def ai_analyze(req: AnalyzeReq):
    return analyze_diary(req.text)
