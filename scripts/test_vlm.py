import io
import json
import time
import mss
import ollama
from PIL import Image

MODEL_NAME = "hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0"

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "screen_type": {
            "type": "string",
            "enum": ["diagram", "shopping", "media_player", "photo", "slides_doc", "code_terminal", "other"],
        },
        "visual_summary": {"type": "string"},
        "key_entities": {"type": "array", "items": {"type": "string"}},
        "privacy_risk": {"type": "string", "enum": ["none", "low", "high"]},
    },
    "required": ["screen_type", "visual_summary", "key_entities", "privacy_risk"],
}

def main() -> None:
    with mss.MSS() as sct:
        raw = sct.grab(sct.monitors[1])
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    try:
        img.thumbnail((512, 512))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        img_bytes = buf.getvalue()
    finally:
        img.close()

    print(f"Sending {len(img_bytes) / 1024:.1f} KB (512px) frame to {MODEL_NAME}...")
    t0 = time.perf_counter()
    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[{
            "role": "user",
            "content": (
                "Describe this screen's main visual content, colors, active song, or product in 1 concise sentence. "
                "List up to 4 unique key_entities with no duplicates."
            ),
            "images": [img_bytes],
        }],
        format=JSON_SCHEMA,
        options={
            "temperature": 0.2,
            "repeat_penalty": 1.25,
            "repeat_last_n": 64,
            "num_predict": 90,
            "num_ctx": 1024,
        },
    )
    ms = (time.perf_counter() - t0) * 1000.0
    raw_out = resp["message"]["content"]
    print(f"Done in {ms:.1f} ms:")
    try:
        print(json.dumps(json.loads(raw_out), indent=2))
    except json.JSONDecodeError:
        print("Raw output:", raw_out)

if __name__ == "__main__":
    main()