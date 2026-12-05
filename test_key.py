from google import genai
from google.genai import types

key = input("Paste Gemini key: ").strip()
client = genai.Client(api_key=key)

try:
    r = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents="A simple blue circle on a white background",
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    ok = any(p.inline_data for p in r.candidates[0].content.parts)
    print("WORKS" if ok else "No image returned")
except Exception as e:
    print("FAILED:", str(e)[:300])