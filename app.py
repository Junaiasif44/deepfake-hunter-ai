# app.py - Deepfake Hunter 2.0 PRO
import hashlib
import html
import io
import ipaddress
import os
import re
import time
import urllib.parse
from datetime import datetime

import numpy as np
import requests
import streamlit as st
from PIL import ExifTags, Image, ImageChops, ImageEnhance, ImageFilter

from db import (
    init_db, signup, login, set_password, delete_account,
    add_history, get_history, delete_history,
    count_usage, log_usage,
)
from hairstyle import analyze_face, SHAPE_INFO, STYLE_DB
from report_pdf import build_pdf

# ------------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------------
MODEL_ID = "dima806/deepfake_vs_real_image_detection"
GEMINI_MODEL = "gemini-2.5-flash"

FAKE_T = 0.65
REAL_T = 0.35

SESSION_TIMEOUT = 30 * 60
MAX_UPLOAD_MB = 5
MAX_PIXELS = 25_000_000
LIMITS_PER_HOUR = {"detect": 30, "gemini": 10, "serp": 10, "hair": 30}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

st.set_page_config(page_title="Deepfake Hunter 2.0", page_icon="🕵️",
                   layout="wide", initial_sidebar_state="expanded")
init_db()

# ------------------------------------------------------------------
# THEME (CSS)
# ------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 600px at 8% -10%, rgba(124,77,255,.28), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(0,229,255,.18), transparent 55%),
    #0b1020;
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
[data-testid="stSidebar"] { background: rgba(16,22,46,.95); border-right: 1px solid rgba(255,255,255,.06); }
.block-container { padding-top: 1.6rem; max-width: 1200px; }

.hero { padding: 26px 30px; border-radius: 22px; margin-bottom: 18px;
  background: linear-gradient(120deg, rgba(124,77,255,.28), rgba(0,229,255,.12));
  border: 1px solid rgba(255,255,255,.10); box-shadow: 0 10px 40px rgba(0,0,0,.35); }
.hero h1 { margin: 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -.5px;
  background: linear-gradient(90deg,#00e5ff,#b388ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 6px 0 0; color: #aab3d9; font-size: 1rem; }
.chips { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
.chip { padding: 5px 12px; border-radius: 999px; font-size: .78rem; color: #cfd6ff;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.10); }

.glass { padding: 18px 20px; border-radius: 18px; margin-bottom: 14px;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08);
  backdrop-filter: blur(8px); }
.glass h4 { margin: 0 0 8px; color: #e8ecff; font-weight: 700; }
.muted { color: #8f9acb; font-size: .85rem; }

.vcard { display: flex; align-items: center; gap: 22px; padding: 22px; border-radius: 20px;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.10); }
.vtitle { font-size: 1.6rem; font-weight: 800; margin: 0; }
.vsub { color: #aab3d9; margin: 4px 0 0; font-size: .9rem; }
.ring { width: 150px; height: 150px; min-width: 150px; border-radius: 50%; display: flex; align-items: center; justify-content: center; }
.ring-in { width: 118px; height: 118px; border-radius: 50%; background: #0f1630; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.ring-in b { font-size: 2rem; color: #fff; line-height: 1; }
.ring-in span { font-size: .68rem; color: #8f9acb; margin-top: 4px; }
.split { display: flex; height: 10px; border-radius: 999px; overflow: hidden; margin-top: 14px; background: rgba(255,255,255,.08); }
.split-l { display: flex; justify-content: space-between; font-size: .78rem; color: #aab3d9; margin-top: 6px; }

.sig { display: flex; gap: 10px; align-items: flex-start; padding: 9px 12px; border-radius: 12px; margin-bottom: 8px;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.06); color: #dfe4ff; font-size: .9rem; }
.dot { width: 10px; height: 10px; min-width: 10px; border-radius: 50%; margin-top: 6px; }

.stat { padding: 18px; border-radius: 18px; text-align: center; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); }
.stat b { display: block; font-size: 2rem; font-weight: 800; }
.stat span { color: #8f9acb; font-size: .82rem; }
.bar { height: 12px; border-radius: 999px; background: rgba(255,255,255,.08); overflow: hidden; margin: 4px 0 12px; }
.bar > div { height: 100%; border-radius: 999px; }

.hrow { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 16px; border-radius: 14px; margin-bottom: 8px;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.06); }
.hrow .n { color: #e8ecff; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 40%; }
.hrow .t { color: #8f9acb; font-size: .8rem; }
.badge { padding: 4px 12px; border-radius: 999px; font-size: .75rem; font-weight: 700; color: #0b1020; }

.user { display: flex; align-items: center; gap: 12px; padding: 14px; border-radius: 16px; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); margin-bottom: 12px; }
.avatar { width: 42px; height: 42px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 800; color: #0b1020; background: linear-gradient(135deg,#00e5ff,#b388ff); }
.user b { color: #fff; display: block; }
.user span { color: #8f9acb; font-size: .78rem; word-break: break-all; }

.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 600; color: #fff; border: 1px solid rgba(255,255,255,.15);
  background: linear-gradient(90deg,#7c4dff,#00b8d4); transition: all .15s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.12); transform: translateY(-1px); border-color: rgba(255,255,255,.35); color: #fff; }
[data-testid="stFileUploaderDropzone"] { border: 2px dashed rgba(0,229,255,.45); border-radius: 18px; background: rgba(255,255,255,.03); }
[data-testid="stImage"] img { border-radius: 16px; border: 1px solid rgba(255,255,255,.10); }
button[data-baseweb="tab"] { font-weight: 600; }
[data-testid="stTextInput"] input { border-radius: 12px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def H(s):
    return "".join(line.strip() for line in s.strip().splitlines())


def get_key(name):
    v = os.getenv(name)
    if v:
        return v
    try:
        return st.secrets[name]
    except Exception:
        return None


def clean_text(s, limit=100):
    return re.sub(r"[\[\]\(\)`*_<>#|]", "", str(s or ""))[:limit]


def esc(s, limit=100):
    return html.escape(str(s or "")[:limit])


def check_limit(user_id, action):
    return count_usage(user_id, action) < LIMITS_PER_HOUR[action]


def read_exif(raw_img):
    out = {}
    try:
        for k, v in raw_img.getexif().items():
            if isinstance(v, bytes):
                continue
            out[ExifTags.TAGS.get(k, str(k))] = str(v)[:80]
    except Exception:
        pass
    return out


def load_safe_image(up):
    data = up.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return None, {}, f"The file must be smaller than {MAX_UPLOAD_MB} MB."
    try:
        Image.open(io.BytesIO(data)).verify()
        raw = Image.open(io.BytesIO(data))
        if raw.format not in ("JPEG", "PNG", "WEBP"):
            return None, {}, "Only JPG, PNG, and WEBP images are supported."
        if raw.width * raw.height > MAX_PIXELS:
            return None, {}, "The image dimensions exceed the supported pixel limit."
        exif = read_exif(raw)
        return raw.convert("RGB"), exif, None
    except Exception:
        return None, {}, "This is not a valid image file."


def safe_public_url(url):
    url = (url or "").strip()
    if len(url) > 500:
        return False
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or not p.hostname:
        return False
    host = p.hostname.lower()
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        if not ipaddress.ip_address(host).is_global:
            return False
    except ValueError:
        pass
    return True


# ------------------------------------------------------------------
# ANALYSIS FUNCTIONS
# ------------------------------------------------------------------
FAKE_WORDS = {"fake", "ai", "artificial", "synthetic", "generated", "deepfake", "spoof"}
REAL_WORDS = {"real", "human", "authentic", "genuine", "live"}
EDIT_TOOLS = ("photoshop", "gimp", "midjourney", "dall", "stable diffusion", "firefly",
              "canva", "snapseed", "lightroom", "faceapp", "facetune")


def fake_probability(preds):
    fake = real = 0.0
    for p in preds:
        tokens = set(re.split(r"[^a-z0-9]+", p["label"].lower()))
        if tokens & FAKE_WORDS:
            fake += p["score"]
        elif tokens & REAL_WORDS:
            real += p["score"]
    if fake + real == 0:
        return 0.5
    return fake / (fake + real)


def verdict_of(fp):
    if fp >= FAKE_T:
        return "FAKE"
    if fp <= REAL_T:
        return "REAL"
    return "UNCERTAIN"


def ela(img, quality=90):
    src = img.copy()
    src.thumbnail((1024, 1024))
    buf = io.BytesIO()
    src.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(src, Image.open(buf).convert("RGB"))
    arr = np.asarray(diff, dtype=np.float32)
    mx = float(arr.max()) or 1.0
    vis = ImageEnhance.Brightness(diff).enhance(min(255.0 / mx, 50.0))
    return vis, round(float(arr.mean()), 2)


def ela_overlay(img, quality=90):
    """Colour heatmap of ELA differences, blended over the image."""
    src = img.copy()
    src.thumbnail((1024, 1024))
    buf = io.BytesIO()
    src.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(src, Image.open(buf).convert("RGB"))
    mag = np.asarray(diff, dtype=np.float32).mean(axis=2)
    mag = (mag / (float(mag.max()) or 1.0) * 255).astype(np.uint8)
    t = np.asarray(Image.fromarray(mag).filter(ImageFilter.GaussianBlur(6)), dtype=np.float32) / 255.0
    t = np.clip(t / (float(t.max()) or 1.0), 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    heat = np.stack([r, g, b], axis=-1) * 255
    alpha = (0.20 + 0.55 * t)[..., None]
    out = np.asarray(src, dtype=np.float32) * (1 - alpha) + heat * alpha
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def build_signals(img, exif):
    s = []
    w, h = img.size
    if not exif:
        s.append(("info", "No EXIF metadata was found. This is common for AI-generated images, but messaging and social platforms may also remove metadata."))
    else:
        sw = (exif.get("Software", "") + " " + exif.get("ImageDescription", "")).lower()
        hit = [t for t in EDIT_TOOLS if t in sw]
        if hit:
            s.append(("warn", f"The metadata references an editing or AI tool: {hit[0].title()}"))
        if exif.get("Make") or exif.get("Model"):
            s.append(("ok", f"Camera information is present ({exif.get('Make', '')} {exif.get('Model', '')}).".replace("  ", " ")))
    if w == h and w in (512, 768, 1024, 1536, 2048):
        s.append(("warn", f"The {w}x{h} dimensions are square and are commonly used by AI image generators."))
    elif w % 64 == 0 and h % 64 == 0 and min(w, h) >= 512:
        s.append(("info", "Both dimensions are multiples of 64, a pattern common in AI-generated images."))
    if max(w, h) < 300:
        s.append(("warn", "The image is very small, so detection may be less reliable."))
    if not s:
        s.append(("ok", "No notable suspicious indicators were found."))
    return s


@st.cache_resource(show_spinner="Loading the detection model. Initial setup may take a moment...")
def load_detector():
    from transformers import pipeline
    return pipeline("image-classification", model=MODEL_ID)


def run_scan(img, exif, name, key, size_bytes):
    preds = load_detector()(img)
    fp = fake_probability(preds)
    vis, ela_mean = ela(img)
    return {
        "key": key, "name": name, "size": size_bytes, "dims": img.size,
        "preds": preds, "fake_prob": fp, "verdict": verdict_of(fp),
        "ela_img": vis, "ela_mean": ela_mean, "exif": exif,
        "signals": build_signals(img, exif), "gemini": None,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def gemini_opinion(img):
    key = get_key("GEMINI_API_KEY")
    if not key:
        return "The GEMINI_API_KEY is not configured. Add it to secrets.toml."
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = (
            "Analyze this image carefully and determine whether it appears to be a genuine "
            "photograph or an AI-generated or deepfake image. Explain relevant evidence "
            "from facial features, skin texture, eyes, hair, background, lighting, and "
            "edges. End with one line stating the verdict and confidence level."
        )
        return client.models.generate_content(model=GEMINI_MODEL, contents=[prompt, img]).text
    except Exception as e:
        print("Gemini error:", e)
        return "Gemini could not provide a response. Please try again later."


def serp_lens(image_url):
    key = get_key("SERPAPI_KEY")
    if not key:
        return None, "The SERPAPI_KEY is not configured."
    try:
        r = requests.get("https://serpapi.com/search.json",
                         params={"engine": "google_lens", "url": image_url, "api_key": key}, timeout=60)
        data = r.json()
        if "error" in data:
            print("SerpApi error:", data["error"])
            return None, "The search could not be completed. Verify the URL or try again later."
        return data.get("visual_matches", [])[:10], None
    except Exception as e:
        print("SerpApi exception:", e)
        return None, "An error occurred during the search. Please try again later."


def report_text(user, scan):
    lines = [
        "DEEPFAKE HUNTER 2.0 - SCAN REPORT",
        "=" * 36,
        f"User     : {user['email']}",
        f"File     : {clean_text(scan['name'])}",
        f"Date     : {scan['time']}",
        f"Size     : {scan['dims'][0]}x{scan['dims'][1]} px",
        "",
        f"VERDICT  : {scan['verdict']}",
        f"Fake chance: {round(scan['fake_prob'] * 100, 1)}%",
        "",
        "Model scores:",
    ]
    lines += [f"  - {p['label']}: {round(p['score'] * 100, 2)}%" for p in scan["preds"]]
    lines += ["", "Signals:"] + [f"  - {t}" for _, t in scan["signals"]]
    if scan.get("gemini"):
        lines += ["", "Gemini second opinion:", scan["gemini"]]
    lines += ["", "Note: AI detection is not guaranteed to be accurate. Use this report as an indication, not definitive evidence."]
    return "\n".join(lines)


# ------------------------------------------------------------------
# UI PIECES
# ------------------------------------------------------------------
VCOL = {"FAKE": "#ff4d6d", "REAL": "#00e676", "UNCERTAIN": "#ffb300"}
VTXT = {
    "FAKE": ("🚨", "Likely AI-Generated or Fake", "The model detected indicators commonly associated with manipulated or synthetic images."),
    "REAL": ("✅", "Likely Authentic", "The model did not detect strong indicators of manipulation or synthetic generation."),
    "UNCERTAIN": ("⚠️", "Inconclusive", "The model could not reach a confident result. Review the forensic signals and Gemini assessment."),
}


def hero(sub):
    st.markdown(H(f"""
    <div class="hero"><h1>🕵️ Deepfake Hunter 2.0</h1><p>{sub}</p>
    <div class="chips"><span class="chip">🧠 AI Detector</span><span class="chip">🔬 Forensics</span>
    <span class="chip">🤖 Gemini 2nd Opinion</span><span class="chip">🔒 Secure Login</span>
    <span class="chip">💇 Hair Style AI</span><span class="chip">📊 Dashboard</span></div></div>"""), unsafe_allow_html=True)


def verdict_card(scan):
    v = scan["verdict"]
    color = VCOL[v]
    icon, title, sub = VTXT[v]
    fake = round(scan["fake_prob"] * 100)
    real = 100 - fake
    st.markdown(H(f"""
    <div class="vcard" style="border-left:6px solid {color}">
      <div class="ring" style="background:conic-gradient({color} {fake * 3.6}deg, rgba(255,255,255,.08) 0deg)">
        <div class="ring-in"><b>{fake}%</b><span>FAKE CHANCE</span></div></div>
      <div style="flex:1">
        <p class="vtitle" style="color:{color}">{icon} {title}</p>
        <p class="vsub">{sub}</p>
        <div class="split"><div style="width:{real}%;background:#00e676"></div><div style="width:{fake}%;background:#ff4d6d"></div></div>
        <div class="split-l"><span>Real {real}%</span><span>Fake {fake}%</span></div>
      </div></div>"""), unsafe_allow_html=True)


def signal_list(signals):
    colors = {"ok": "#00e676", "warn": "#ffb300", "info": "#4dabf7"}
    for level, text in signals:
        st.markdown(H(f'<div class="sig"><div class="dot" style="background:{colors[level]}"></div><div>{esc(text, 300)}</div></div>'),
                    unsafe_allow_html=True)


def stat(label, value, color):
    return H(f'<div class="stat"><b style="color:{color}">{value}</b><span>{label}</span></div>')


# ------------------------------------------------------------------
# SESSION + TIMEOUT
# ------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is not None:
    if time.time() - st.session_state.get("last_active", 0) > SESSION_TIMEOUT:
        st.session_state.clear()
        st.session_state.user = None
        st.session_state.timeout_msg = True
    else:
        st.session_state.last_active = time.time()

# ------------------------------------------------------------------
# LOGIN PAGE
# ------------------------------------------------------------------
if st.session_state.user is None:
    _, mid, _ = st.columns([0.6, 2, 0.6])
    with mid:
        hero("Determine whether an image is authentic or AI-generated. Sign in to begin.")
        if st.session_state.pop("timeout_msg", False):
            st.warning("You were logged out due to inactivity. Please sign in again.")
        tab_login, tab_signup = st.tabs(["🔑 Login", "✨ Sign up"])
        with tab_login:
            le = st.text_input("Gmail", key="login_email", placeholder="name@gmail.com")
            lp = st.text_input("Password", type="password", key="login_pw")
            if st.button("Sign In", type="primary", width="stretch"):
                u, err = login(le, lp)
                if u:
                    st.session_state.user = u
                    st.session_state.last_active = time.time()
                    st.rerun()
                else:
                    st.error(err)
        with tab_signup:
            sn = st.text_input("Username (3–20 characters: letters, numbers, or underscores)", key="su_name")
            se = st.text_input("Gmail", key="su_email", placeholder="name@gmail.com")
            sp = st.text_input("Password (8+ characters, with uppercase, lowercase, and numeric characters)", type="password", key="su_pw")
            if st.button("Create Account", width="stretch"):
                ok, msg = signup(sn, se, sp)
                (st.success if ok else st.error)(msg)
    st.stop()

user = st.session_state.user

# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(H(f"""<div class="user"><div class="avatar">{esc(user['username'][:1].upper(), 1)}</div>
    <div><b>{esc(user['username'], 30)}</b><span>{esc(user['email'], 60)}</span></div></div>"""), unsafe_allow_html=True)
    st.markdown("**Hourly Usage**")
    for action, label in (("detect", "Scans"), ("gemini", "Gemini"), ("serp", "Online trace"), ("hair", "Hair Style")):
        used = count_usage(user["id"], action)
        lim = LIMITS_PER_HOUR[action]
        st.progress(min(used / lim, 1.0), text=f"{label}: {used}/{lim}")
    st.divider()
    st.caption("Tip: Use a clear, full-resolution original image for the most reliable result. Compressed copies from messaging and social media apps may reduce accuracy.")
    if st.button("🚪 Log Out", width="stretch"):
        st.session_state.clear()
        st.rerun()

# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
hero(f"Welcome, {esc(user['username'], 30)}. Upload an image to start an automatic scan.")
tab_scan, tab_hair, tab_dash, tab_hist, tab_acc = st.tabs(["🔍 Scan", "💇 Hair Style", "📊 Dashboard", "🕘 History", "⚙️ Account"])

# ============================ SCAN ============================
with tab_scan:
    up = st.file_uploader(f"📤 Upload an image (JPG, PNG, or WEBP; maximum {MAX_UPLOAD_MB} MB)",
                          type=["jpg", "jpeg", "png", "webp"])
    if not up:
        c1, c2, c3 = st.columns(3)
        for col, ic, t, d in (
            (c1, "1️⃣", "Upload", "Select an image to analyze."),
            (c2, "2️⃣", "Automatic Analysis", "The AI model will begin automatically; no additional action is required."),
            (c3, "3️⃣", "Review the Result", "View the classification along with supporting forensic indicators."),
        ):
            col.markdown(H(f'<div class="glass"><h4>{ic} {t}</h4><span class="muted">{d}</span></div>'), unsafe_allow_html=True)
    else:
        img, exif, err = load_safe_image(up)
        if err:
            st.error(err)
        else:
            key = hashlib.sha256(up.getvalue()).hexdigest()
            scan = st.session_state.get("scan")
            if not scan or scan["key"] != key:
                scan = None
                if not check_limit(user["id"], "detect"):
                    st.error("Your hourly scan limit has been reached. Please try again later.")
                else:
                    with st.spinner("Running AI analysis..."):
                        scan = run_scan(img, exif, up.name, key, len(up.getvalue()))
                    log_usage(user["id"], "detect")
                    add_history(user["id"], up.name, scan["verdict"], round(scan["fake_prob"] * 100, 1))
                    st.session_state.scan = scan

            if scan:
                left, right = st.columns([1, 1.3], gap="large")
                # ---- PART 2: yahan se paste karo ----
                with left:
                    st.image(img, caption=clean_text(up.name), width="stretch")
                with right:
                    verdict_card(scan)
                    st.write("")
                    m1, m2, m3 = st.columns(3)
                    m1.markdown(stat("Size", f"{scan['dims'][0]}×{scan['dims'][1]}", "#4dabf7"), unsafe_allow_html=True)
                    m2.markdown(stat("File", f"{round(scan['size'] / 1024)} KB", "#b388ff"), unsafe_allow_html=True)
                    top = max(scan["preds"], key=lambda p: p["score"])
                    m3.markdown(stat("Model confidence", f"{round(top['score'] * 100)}%", "#00e5ff"), unsafe_allow_html=True)
                    st.write("")
                    d1, d2 = st.columns(2)
                    d1.download_button("📄 Report (TXT)", report_text(user, scan),
                                       file_name="deepfake_report.txt", width="stretch")
                    try:
                        pdf_bytes = build_pdf(user, scan, img, ela_overlay(img))
                        d2.download_button("📑 Report (PDF)", pdf_bytes, file_name="deepfake_report.pdf",
                                           mime="application/pdf", width="stretch")
                    except Exception as e:
                        print("PDF error:", e)
                        d2.caption("PDF report is unavailable right now.")

                st.write("")
                t1, t2, t3, t4 = st.tabs(["🔬 Forensics", "🧾 Metadata", "🤖 Gemini Second Opinion", "🌐 Online Trace"])

                with t1:
                    a, b = st.columns([1, 1], gap="large")
                    with a:
                        st.markdown("**ELA Heatmap** (Error Level Analysis)")
                        st.image(scan["ela_img"], width="stretch")
                        st.markdown("**Heat overlay** (hot colours = stronger differences)")
                        st.image(ela_overlay(img), width="stretch")
                        st.caption(f"Average ELA level: {scan['ela_mean']}. Bright, distinct regions can indicate different compression levels, which may suggest editing. This is an indicator, not proof.")
                    with b:
                        st.markdown("**Indicators**")
                        signal_list(scan["signals"])
                        with st.expander("Detailed model scores"):
                            for p in scan["preds"]:
                                st.write(f"{p['label']}: {round(p['score'] * 100, 2)}%")

                with t2:
                    if scan["exif"]:
                        st.dataframe([{"Tag": k, "Value": v} for k, v in scan["exif"].items()],
                                     width="stretch", hide_index=True)
                    else:
                        st.info("No metadata was found in this image.")

                with t3:
                    st.caption("Gemini reviews the image independently and gives its own assessment. Compare it with the detector result.")
                    if st.button("🤖 Ask Gemini", key="ask_gemini"):
                        if not check_limit(user["id"], "gemini"):
                            st.error("Your hourly Gemini limit has been reached.")
                        else:
                            with st.spinner("Gemini is reviewing the image..."):
                                scan["gemini"] = gemini_opinion(img)
                            log_usage(user["id"], "gemini")
                    if scan["gemini"]:
                        st.info(scan["gemini"])

                with t4:
                    st.caption("Find where this image appears online. Requires a SerpApi key and a public https image URL.")
                    url = st.text_input("Image URL (https://...)", key="serp_url")
                    if st.button("🌐 Search Online", key="serp_btn") and url:
                        if not safe_public_url(url):
                            st.error("Only public https URLs are allowed.")
                        elif not check_limit(user["id"], "serp"):
                            st.error("Your hourly search limit has been reached.")
                        else:
                            with st.spinner("Searching..."):
                                matches, serr = serp_lens(url)
                            log_usage(user["id"], "serp")
                            if serr:
                                st.error(serr)
                            elif not matches:
                                st.warning("No matches were found.")
                            else:
                                for m in matches:
                                    link = str(m.get("link", ""))
                                    if link.startswith(("http://", "https://")):
                                        st.markdown(f"- [{clean_text(m.get('title', 'Link'))}]({link}) — {clean_text(m.get('source', ''), 50)}")

                st.caption("⚠️ No AI detector is 100% accurate. Treat this result as an indication, not final proof.")

# =========================== HAIR STYLE ===========================
with tab_hair:
    st.markdown("### 💇 Hair Style AI")
    st.caption("Upload a clear, front-facing photo. The AI measures your face shape and suggests hairstyles that suit it. "
               "Your photo is analysed in memory and is not saved.")
    gender = st.radio("Show styles for", ["Men", "Women"], horizontal=True, key="hair_gender")
    hup = st.file_uploader("📤 Upload a front-facing photo (JPG, PNG, or WEBP)",
                           type=["jpg", "jpeg", "png", "webp"], key="hair_upload")
    if hup:
        himg, _, herr = load_safe_image(hup)
        if herr:
            st.error(herr)
        else:
            hkey = hashlib.sha256(hup.getvalue()).hexdigest()
            hres = st.session_state.get("hair_res")
            if not hres or hres["key"] != hkey:
                hres = None
                if not check_limit(user["id"], "hair"):
                    st.error("Your hourly Hair Style limit has been reached. Please try again later.")
                else:
                    with st.spinner("Analysing your face shape..."):
                        out, herr2 = analyze_face(himg)
                    log_usage(user["id"], "hair")
                    if herr2:
                        st.error(herr2)
                    else:
                        hres = {"key": hkey, **out}
                        st.session_state.hair_res = hres
            if hres:
                shape = hres["shape"]
                hl, hr = st.columns([1, 1.3], gap="large")
                with hl:
                    st.image(hres["annotated"], caption="Measurements used: forehead, cheekbones, jaw, and face length", width="stretch")
                with hr:
                    st.markdown(H(f"""<div class="vcard" style="border-left:6px solid #b388ff">
                      <div style="flex:1"><p class="vsub">Your face shape</p>
                      <p class="vtitle" style="color:#b388ff">{esc(shape, 20)}</p>
                      <p class="vsub">{esc(SHAPE_INFO[shape], 250)}</p></div></div>"""), unsafe_allow_html=True)
                    st.write("")
                    rt = hres["ratios"]
                    k1, k2, k3 = st.columns(3)
                    k1.markdown(stat("Length / width", f"{rt['length_width']:.2f}", "#ffb300"), unsafe_allow_html=True)
                    k2.markdown(stat("Jaw / cheeks", f"{rt['jaw_cheek']:.2f}", "#00e676"), unsafe_allow_html=True)
                    k3.markdown(stat("Forehead / cheeks", f"{rt['forehead_cheek']:.2f}", "#00e5ff"), unsafe_allow_html=True)
                    for w in hres["warnings"]:
                        st.warning(w)
                st.write("")
                st.markdown(f"**Recommended hairstyles for {gender.lower()} with a {shape.lower()} face**")
                sc = st.columns(2)
                for i, (name, why) in enumerate(STYLE_DB[shape][gender]):
                    sc[i % 2].markdown(H(f'<div class="glass"><h4>✂️ {esc(name, 60)}</h4><span class="muted">{esc(why, 200)}</span></div>'),
                                       unsafe_allow_html=True)
                st.info("Better to avoid: " + STYLE_DB[shape]["avoid"])
                st.caption("⚠️ This is a guide based on facial proportions. Hair type, density, and personal taste matter too, so ask your barber or stylist.")
    else:
        c1, c2, c3 = st.columns(3)
        for col, ic, t, d in (
            (c1, "1️⃣", "Upload", "Choose a clear front-facing photo."),
            (c2, "2️⃣", "Face Analysis", "468 face points are measured automatically."),
            (c3, "3️⃣", "Get Styles", "See your face shape and matching hairstyles."),
        ):
            col.markdown(H(f'<div class="glass"><h4>{ic} {t}</h4><span class="muted">{d}</span></div>'), unsafe_allow_html=True)

# =========================== DASHBOARD ===========================
with tab_dash:
    rows = get_history(user["id"])
    total = len(rows)
    n_fake = sum(1 for r in rows if str(r["result"]).upper() == "FAKE")
    n_real = sum(1 for r in rows if str(r["result"]).upper() == "REAL")
    n_unc = total - n_fake - n_real
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(stat("Total scans", total, "#4dabf7"), unsafe_allow_html=True)
    c2.markdown(stat("Fake detected", n_fake, "#ff4d6d"), unsafe_allow_html=True)
    c3.markdown(stat("Real detected", n_real, "#00e676"), unsafe_allow_html=True)
    c4.markdown(stat("Inconclusive", n_unc, "#ffb300"), unsafe_allow_html=True)
    st.write("")
    if total:
        st.markdown("**Result distribution**")
        for label, n, color in (("Fake", n_fake, "#ff4d6d"), ("Real", n_real, "#00e676"), ("Inconclusive", n_unc, "#ffb300")):
            pct = round(n * 100 / total)
            st.markdown(H(f'<div class="muted">{label} · {pct}%</div><div class="bar"><div style="width:{pct}%;background:{color}"></div></div>'),
                        unsafe_allow_html=True)
        if total >= 2:
            st.markdown("**Fake-probability trend (last 30 scans)**")
            st.area_chart([float(r["score"] or 0) for r in reversed(rows)][-30:], height=220)
    else:
        st.info("No scans yet. Analyze an image in the Scan tab first.")

# ============================ HISTORY ============================
with tab_hist:
    rows = get_history(user["id"])
    if rows:
        BADGE = {"FAKE": "#ff4d6d", "REAL": "#00e676", "UNCERTAIN": "#ffb300"}
        for r in rows[:100]:
            v = str(r["result"]).upper()
            color = BADGE.get(v, "#9aa4d4")
            st.markdown(H(f"""<div class="hrow"><div class="n">{esc(r['filename'], 60)}</div>
            <div class="t">{esc(r['created_at'], 25)}</div>
            <div style="color:#aab3d9;font-size:.85rem">{round(float(r['score'] or 0))}% fake</div>
            <span class="badge" style="background:{color}">{esc(v, 12)}</span></div>"""), unsafe_allow_html=True)
        st.write("")
        if st.button("🗑️ Delete My History"):
            delete_history(user["id"])
            st.session_state.pop("scan", None)
            st.rerun()
    else:
        st.info("No history yet.")

# ============================ ACCOUNT ============================
with tab_acc:
    st.subheader("🔑 Change Password")
    old = st.text_input("Current password", type="password", key="cp_old")
    new = st.text_input("New password", type="password", key="cp_new")
    if st.button("Update Password"):
        u, err = login(user["email"], old)
        if not u:
            st.error(err)
        else:
            ok, msg = set_password(user["id"], new)
            (st.success if ok else st.error)(msg)

    st.divider()
    st.subheader("🗑️ Delete Account")
    st.caption("This permanently deletes your account and all of your history.")
    dpw = st.text_input("Enter your password", type="password", key="del_pw")
    sure = st.checkbox("I understand this cannot be undone")
    if st.button("Delete Account") and sure:
        u, err = login(user["email"], dpw)
        if not u:
            st.error(err)
        else:
            delete_account(user["id"])
            st.session_state.clear()
            st.rerun()