import sys
from faster_whisper import WhisperModel

def t(x):
    return f"{int(x // 60):02d}:{x % 60:04.1f}"

m = WhisperModel("small", compute_type="int8")
segs, _ = m.transcribe(sys.argv[1])
for s in segs:
    print(f"[{t(s.start)} - {t(s.end)}] {s.text.strip()}")