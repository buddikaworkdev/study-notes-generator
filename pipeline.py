import re
import os
import json
import google.generativeai as genai
from pydantic import BaseModel, Field
from typing import List
from youtube_transcript_api import YouTubeTranscriptApi

# ---------- Transcript Retrieval ----------

def get_video_id_from_url(video_url):
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", video_url)
    if not match:
        raise ValueError(f"Invalid YouTube URL: {video_url}")
    return match.group(1)


def get_transcript(video_url):
    video_id = get_video_id_from_url(video_url)
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    selected = None
    for t in transcript_list:
        if t.language_code == 'en':
            selected = t
            break

    if not selected:
        available = list(transcript_list)
        if not available:
            raise ValueError("No transcripts available for this video.")
        selected = available[0]

    data = selected.fetch()
    return " ".join(item.text for item in data)


# ---------- Cornell-Style Notes Schema (used for validation only) ----------

class KeyTerm(BaseModel):
    term: str = Field(description="A key term, concept, formula, or question from the lecture")
    explanation: str = Field(description="Explanation for this term")

class NoteSection(BaseModel):
    heading: str = Field(description="Topic heading for this section of the video")
    points: List[str] = Field(description="Detailed bullet points explaining this topic")

class CornellNotes(BaseModel):
    title: str = Field(description="A short descriptive title for the video's topic")
    key_terms: List[KeyTerm] = Field(description="Key terms/cue column - important concepts, formulas, and questions")
    notes: List[NoteSection] = Field(description="Main detailed notes, organized by topic sections")
    summary: str = Field(description="A summary of the entire video")


def _extract_json_object(raw_text):
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in model response")
    json_str = text[start:end + 1]
    return json.loads(json_str, strict=False)


# ---------- Note Generation ----------

def generate_study_notes(transcript_text, gemini_key, output_language="English"):
    genai.configure(api_key=gemini_key)
    model = genai.GenerativeModel('models/gemini-flash-lite-latest')

    MAX_TRANSCRIPT_CHARS = 30000
    if len(transcript_text) > MAX_TRANSCRIPT_CHARS:
        transcript_text = transcript_text[:MAX_TRANSCRIPT_CHARS]

    prompt = f"""
    Create detailed Cornell-style study notes from this lecture transcript.
    The transcript may be in any language, but write ALL output in {output_language}.
    Keep mathematical formulas, equations, and symbols in standard math
    notation (numbers, operators, Greek letters, etc.) even when the rest
    of the text is in {output_language} - do not translate formulas.

    Respond with ONLY a valid JSON object, nothing else - no markdown, no
    explanation, no code fences. Use exactly this structure:

    {{
      "title": "short title here",
      "key_terms": [
        {{"term": "term here", "explanation": "clear explanation, 1-2 sentences"}}
      ],
      "notes": [
        {{"heading": "section heading", "points": ["detailed point 1", "detailed point 2"]}}
      ],
      "summary": "6-8 sentence summary here"
    }}

    Rules:
    - key_terms: include EVERY important term, concept, formula, name, or
      definition mentioned in the video, however minor (typically 10-20 items).
      Do not skip terms just because they seem minor - a student needs the
      full list for revision.
    - CRITICAL: Whenever the video mentions a mathematical formula, equation,
      or notation (e.g. probability formulas, statistical formulas, any
      symbolic expression), you MUST include it explicitly and exactly as
      stated, written in plain text math notation (e.g. P(A∩B) = P(A) × P(B),
      P(A|B) = P(A∩B) / P(B)). Add a dedicated key term for each formula
      with the formula itself in the term field and its meaning/when to use
      it in the explanation field. Also include the formula inline in the
      relevant note section's points, with a short worked example if the
      video gives one.
    - notes: organize into as many topic sections as the video naturally covers
      (typically 6-12 sections, following the video's own structure/order).
      Each section should have 5-10 detailed bullet points. For every point:
      * Explain the WHY and HOW, not just the WHAT.
      * Include every example, number, formula, comparison, or case mentioned
        in the video for that topic - do not summarize examples away.
      * If the speaker explains something step-by-step (including solving
        a formula/equation), capture each step as its own point.
    - Each point should read like a mini-paragraph a student could study from
      directly (roughly 20-35 words), not a short fragment.
    - summary: 6-8 sentences covering all major topics from the video in order.
    - Treat brevity as LESS important than completeness here - it is fine for
      the notes to be long. Only avoid literal repetition of the same sentence.
    - Base content strictly on the transcript below.

    Transcript:
    {transcript_text}
    """

    response = model.generate_content(
        prompt,
        generation_config={
            "response_mime_type": "application/json",
            "max_output_tokens": 16384,
            "temperature": 0.3,
        }
    )

    try:
        candidate = response.candidates[0]
        print(f"[DEBUG] finish_reason: {candidate.finish_reason}")
        print(f"[DEBUG] response length: {len(response.text)} chars")
    except Exception as diag_err:
        print(f"[DEBUG] Could not read diagnostics: {diag_err}")

    try:
        data = _extract_json_object(response.text)
        return CornellNotes(**data)
    except Exception as e:
        raise ValueError(
            f"Model response could not be parsed as complete notes "
            f"(response length: {len(response.text)} chars). Original error: {e}"
        )