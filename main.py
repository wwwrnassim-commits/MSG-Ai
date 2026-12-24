import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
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

@app.get("/")
def home():
    return {"status": "MSG Ai Server is Running!"}

@app.post("/chat")
async def chat_endpoint(
    message: str = Form(default=""),
    media: UploadFile = File(default=None),
    audio: UploadFile = File(default=None),
):
    try:
        contents = [
            "أنت مساعد ذكي متعدد اللغات اسمك MSG Ai. اكتشف لغة المستخدم تلقائياً (سواء كانت نصاً أو صوتاً أو صورة أو فيديو) وأجب بنفس اللغة بدقة واحترافية."
        ]

        if message.strip():
            contents.append(message)

        if media is not None:
            file_bytes = await media.read()
            mime_type = media.content_type or "image/jpeg"
            contents.append(
                types.Part.from_bytes(data=file_bytes, mime_type=mime_type)
            )

        if audio is not None:
            audio_bytes = await audio.read()
            audio_mime = audio.content_type or "audio/m4a"
            contents.append(
                types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime)
            )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
        )

        return {"reply": response.text}

    except Exception as e:
        return {"reply": f"⚠️ حدث خطأ في الخادم: {str(e)}"}
