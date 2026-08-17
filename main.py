import os
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from pipeline import get_transcript, generate_study_notes

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_KEY")

app = FastAPI(title="Study Notes Generator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class VideoRequest(BaseModel):
    video_url: str
    output_language: str = "English"


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/generate-notes")
def generate_notes_endpoint(request: VideoRequest):
    try:
        transcript_text = get_transcript(request.video_url)
        notes = generate_study_notes(transcript_text, GEMINI_KEY, request.output_language)
        return notes.model_dump()
    except Exception as e:
        print("=" * 60)
        print("ACTUAL ERROR:")
        traceback.print_exc()
        print("=" * 60)
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/", StaticFiles(directory="static", html=True), name="static")