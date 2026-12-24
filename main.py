import os
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class ChatRequest(BaseModel):
    message: Optional[str] = ""
    media_base64: Optional[str] = None
    mime_type: Optional[str] = None

@app.get("/")
def home():
    return {"status": "MSG Ai Server is running"}

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        contents = []

        if req.media_base64 and req.mime_type:
            media_bytes = base64.b64decode(req.media_base64)
            if len(media_bytes) == 0:
                raise HTTPException(status_code=400, detail="الملف المرسل فارغ")
            contents.append(
                types.Part.from_bytes(
                    data=media_bytes,
                    mime_type=req.mime_type,
                )
            )

        prompt = req.message.strip() if req.message else ""
        if not prompt and req.media_base64:
            if req.mime_type.startswith("audio"):
                prompt = "Listen to this audio message and respond directly in the same language spoken."
            else:
                prompt = "Analyze this media and respond helpfully."

        if prompt:
            contents.append(prompt)

        if not contents:
            return {"reply": "Please send a message or media."}

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
        )
        return {"reply": response.text}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
