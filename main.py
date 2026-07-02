import json
import os
import tempfile
import boto3
from contextlib import asynccontextmanager
from faster_whisper import WhisperModel
from fastapi import FastAPI, File, Form, UploadFile, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

# #265 fix: use the env var NAME, not its value
WHISPER_API_KEY = os.environ.get("WHISPER_API_KEY", "")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25MB

model = None


# Deprecation fix: use lifespan instead of @app.on_event("startup")
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = WhisperModel("base", device="cpu", compute_type="int8")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("/app/static/index.html") as f:
        return f.read()


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/transcribe")
async def transcribe(
    request: Request,
    audio: UploadFile = File(...),
    cleanup: str = Form("false"),
    x_api_key: str = Header(default="")
):
    # Auth check — short-circuits only if key is configured
    if WHISPER_API_KEY and x_api_key != WHISPER_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Upload size limit — reject before reading into memory
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 25MB)")

    do_cleanup = cleanup.lower() == "true"
    content_type = audio.content_type or ""
    if "webm" in content_type:                              suffix = ".webm"
    elif "mp4" in content_type or "m4a" in content_type:   suffix = ".mp4"
    elif "wav" in content_type:                             suffix = ".wav"
    elif "mpeg" in content_type or "mp3" in content_type:  suffix = ".mp3"
    elif "ogg" in content_type:                             suffix = ".ogg"
    else:                                                   suffix = ".webm"

    # Temp file: assign path before write so finally can always clean up
    tmp_path = None
    try:
        data = await audio.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 25MB)")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        raw_text = ""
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

    except HTTPException:
        raise
    except Exception as e:
        # Error exposure fix: log internally, return generic message to client
        import logging
        logging.getLogger("whisper-web").error("Transcribe error: %s", e, exc_info=True)
        return JSONResponse(
            {"text": raw_text if 'raw_text' in dir() else "", "cleaned": False,
             "error": "Transcription failed"},
            status_code=500
        )
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
