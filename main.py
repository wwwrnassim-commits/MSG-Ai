import os
import tempfile
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from google import genai

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

@app.post("/process")
async def process_media(
    file: UploadFile = File(None),
    text: str = Form(""),
    language: str = Form("ar")
):
    contents = []
    temp_path = None
    uploaded_file = None

    try:
        if file and file.filename:
            suffix = os.path.splitext(file.filename)[1] or ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(await file.read())
                temp_path = temp_file.name
            uploaded_file = client.files.upload(file=temp_path)
            contents.append(uploaded_file)

        prompt = (
            f"أنت مساعد ذكي متعدد اللغات. لغة جهاز المستخدم هي ({language}). "
            f"رسالة المستخدم النصية: '{text}'. "
            "حلل الملف المرفق (صورة، فيديو، أو صوت) إن وجد، وأجب المستخدم بشكل احترافي ومباشر وبنفس اللغة التي استخدمها."
        )
        contents.append(prompt)

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents
        )

        if uploaded_file:
            client.files.delete(name=uploaded_file.name)

        return {"status": "success", "reply": response.text}

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
