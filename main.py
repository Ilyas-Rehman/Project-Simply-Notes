import os
from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

app = FastAPI()
m = WhisperModel("small", compute_type="int8")
os.makedirs("uploads", exist_ok=True)

def t(x):
    return f"{int(x // 60):02d}:{x % 60:04.1f}"

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/transcribe")
def transcribe(f: UploadFile):
    p = "uploads/latest.webm"
    with open(p, "wb") as out:
        out.write(f.file.read())
    segs, _ = m.transcribe(p)
    return [{"start": t(s.start), "end": t(s.end), "text": s.text.strip()} for s in segs]