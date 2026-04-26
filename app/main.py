import json
import os
import tempfile
import boto3
from faster_whisper import WhisperModel
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI()
model = None

@app.on_event("startup")
async def load_model():
    global model
    model = WhisperModel("base", device="cpu", compute_type="int8")

@app.get("/", response_class=HTMLResponse)
async def index():
    with open("/app/static/index.html") as f:
        return f.read()

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    cleanup: str = Form("false")
):
    do_cleanup = cleanup.lower() == "true"

    content_type = audio.content_type or ""
    if "webm" in content_type:   suffix = ".webm"
    elif "mp4" in content_type:  suffix = ".mp4"
    elif "wav" in content_type:  suffix = ".wav"
    elif "mpeg" in content_type or "mp3" in content_type: suffix = ".mp3"
    elif "ogg" in content_type:  suffix = ".ogg"
    else:                         suffix = ".webm"

    # Write to a generic temp file, let ffmpeg figure out the codec
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    raw_text = ""
    try:
        segments, _ = model.transcribe(tmp_path, beam_size=5)
        raw_text = " ".join(seg.text.strip() for seg in segments).strip()

        if not raw_text:
            return JSONResponse({"text": "", "cleaned": False, "error": "No speech detected"})

        if not do_cleanup:
            return JSONResponse({"text": raw_text, "cleaned": False})

        bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
        payload = {
            "messages": [{
                "role": "user",
                "content": [{
                    "text": (
                        "Fix punctuation and capitalisation. Remove filler words "
                        "(um, uh, er, like, you know, sort of, basically). "
                        "Make this read naturally as written text. "
                        "Do not change the meaning or add anything. "
                        "Return only the cleaned text with no commentary.\n\n"
                        f"Transcript: {raw_text}"
                    )
                }]
            }],
            "inferenceConfig": {"maxTokens": 1000}
        }
        response = bedrock.invoke_model(
            modelId="us.amazon.nova-micro-v1:0",
            body=json.dumps(payload)
        )
        body = json.loads(response["body"].read())
        clean_text = body["output"]["message"]["content"][0]["text"].strip()
        return JSONResponse({"text": clean_text, "cleaned": True})

    except Exception as e:
        return JSONResponse(
            {"text": raw_text, "cleaned": False, "error": str(e)},
            status_code=500
        )
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
