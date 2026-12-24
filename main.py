import os
import base64
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from google import genai
from google.genai import types

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class ChatRequest(BaseModel):
    message: Optional[str] = ""
    media_base64: Optional[str] = None
    media_mime: Optional[str] = None
    audio_base64: Optional[str] = None
    audio_mime: Optional[str] = None

@app.get("/")
def home():
    return {"status": "MSG Ai Server is Running!"}

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    try:
        contents = [
            "أنت مساعد ذكي متعدد اللغات اسمك MSG Ai. أجب بلغة المستخدم بوضوح واحترافية."
        ]

        if req.message and req.message.strip():
            contents.append(req.message)

        if req.media_base64 and req.media_mime:
            file_bytes = base64.b64decode(req.media_base64)
            contents.append(
                types.Part.from_bytes(data=file_bytes, mime_type=req.media_mime)
            )

        if req.audio_base64 and req.audio_mime:
            audio_bytes = base64.b64decode(req.audio_base64)
            contents.append(
                types.Part.from_bytes(data=audio_bytes, mime_type=req.audio_mime)
            )

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
        )

        return {"reply": response.text}

    except Exception as e:
        return {"reply": f"⚠️ خطأ في الخادم: {str(e)}"}
