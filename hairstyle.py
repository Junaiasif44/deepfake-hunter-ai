# hairstyle.py - Hair Style AI: face shape detection + hairstyle suggestions
import os
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

MODEL_FILE = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
_landmarker = None

# MediaPipe Face Mesh landmark indexes used for the measurements
IDX = {
    "top": 10, "chin": 152,            # face length
    "cheek_l": 234, "cheek_r": 454,    # cheekbone width
    "jaw_l": 172, "jaw_r": 397,        # jaw width
    "fore_l": 54, "fore_r": 284,       # forehead width
    "eye_l": 33, "eye_r": 263, "nose": 1,
}

SHAPE_INFO = {
    "Oval": "Balanced proportions. The face is longer than it is wide, with a softly rounded jaw. Most styles suit this shape.",
    "Round": "Width and length are almost equal, with soft cheeks and a rounded jaw. The goal is to add height and create angles.",
    "Square": "A strong, wide jaw and a forehead of similar width. The goal is to soften the angles.",
    "Heart": "A wider forehead that narrows to a smaller chin. The goal is to add balance around the jaw and chin.",
    "Long": "The face is clearly longer than it is wide. The goal is to add width and avoid extra height.",
}

STYLE_DB = {
    "Oval": {
        "Men": [("Textured quiff", "Shows off balanced proportions and adds a modern look."),
                ("Classic side part", "Clean, professional and works with any length."),
                ("Slick back with taper", "Highlights the forehead and jawline."),
                ("Textured crop", "Low-maintenance and keeps the shape neat.")],
        "Women": [("Long layers", "Frames the face without hiding its natural balance."),
                  ("Chin-length bob", "Sharp and stylish on balanced faces."),
                  ("Pixie cut", "Shows off the cheekbones and jawline."),
                  ("Soft waves", "Adds movement while keeping proportions even.")],
        "avoid": "Very heavy fringes that cover most of the face, because they hide the natural balance.",
    },
    "Round": {
        "Men": [("High fade with tall quiff", "Adds height, which makes the face look longer."),
                ("Pompadour", "Volume on top creates a longer vertical line."),
                ("Faux hawk", "Draws the eye upward and adds angles."),
                ("Side part with short sides", "Creates structure and a sharper outline.")],
        "Women": [("Long layers below the chin", "Elongates the face and slims the cheeks."),
                  ("Asymmetrical lob", "Angled lines break up the roundness."),
                  ("Side-swept bangs", "Adds diagonal lines across the face."),
                  ("High ponytail or top knot", "Adds height at the crown.")],
        "avoid": "Rounded bowl-like cuts and chin-length blunt bobs, which add width at the cheeks.",
    },
    "Square": {
        "Men": [("Textured crop", "Soft texture on top reduces the sharp jaw lines."),
                ("Side-swept longer top", "Softens the forehead and jaw angles."),
                ("Crew cut", "Clean and masculine; suits a strong jawline."),
                ("Classic side part", "A smooth line that balances a wide jaw.")],
        "Women": [("Soft waves", "Curves soften strong angles."),
                  ("Layered cut with side-swept bangs", "Breaks up the straight jaw lines."),
                  ("Long layers", "Frames the face and adds softness."),
                  ("Textured lob", "Brushes against the jaw and softens it.")],
        "avoid": "Blunt straight cuts at jaw level and a severe centre part, which emphasise the angles.",
    },
    "Heart": {
        "Men": [("Side-swept fringe", "Reduces the width of the forehead."),
                ("Medium-length textured style", "Adds balance towards the jaw."),
                ("Side part with natural volume", "Softens the forehead area."),
                ("Short sides with light stubble", "Adds visual weight to the chin.")],
        "Women": [("Chin-length bob", "Adds width at the jaw to balance the forehead."),
                  ("Side-swept bangs", "Covers part of the forehead."),
                  ("Curtain bangs", "Soft framing that narrows the forehead."),
                  ("Long layers starting at the chin", "Adds fullness near the lower face.")],
        "avoid": "Heavy volume at the crown and tight styles pulled back from the forehead.",
    },
    "Long": {
        "Men": [("Forward fringe", "Shortens the length of the forehead."),
                ("Textured crop with fringe", "Reduces the look of height."),
                ("Medium-length side part", "Adds width at the sides."),
                ("Messy medium-length style", "Adds fullness at the sides.")],
        "Women": [("Curtain bangs", "Shortens the forehead and adds width."),
                  ("Chin-length bob with volume", "Adds width around the face."),
                  ("Soft waves or curls", "Adds fullness at the sides."),
                  ("Layered shag", "Creates volume and breaks up the length.")],
        "avoid": "Tall quiffs, very long straight hair and flat centre parts, which add extra length.",
    },
}


def _model_path():
    """Find face_landmarker.task next to the app, otherwise download it once."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    if os.path.exists(here):
        return here
    tmp = os.path.join(tempfile.gettempdir(), MODEL_FILE)
    if not os.path.exists(tmp) or os.path.getsize(tmp) < 1_000_000:
        urllib.request.urlretrieve(MODEL_URL, tmp)
    return tmp


def _get_landmarks(arr):
    """Return an (N, 2) array of normalised landmarks, or None when no face is found.
    Works with old mediapipe (solutions API) and new mediapipe (Tasks API)."""
    global _landmarker
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                             refine_landmarks=False,
                                             min_detection_confidence=0.5) as fm:
            res = fm.process(arr)
        if not res.multi_face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)
    from mediapipe.tasks.python import BaseOptions, vision
    if _landmarker is None:
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path()),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.5)
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr))
    res = _landmarker.detect(image)
    if not res.face_landmarks:
        return None
    return np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float32)


def classify(length, cheek, jaw, fore):
    """Return (shape, ratios). Rule-based, using simple facial ratios."""
    lw = length / cheek      # face length / cheekbone width
    jr = jaw / cheek         # jaw width / cheekbone width
    fr = fore / cheek        # forehead width / cheekbone width
    if lw >= 1.38:
        shape = "Long"
    elif fr - jr >= 0.10 and jr < 0.85:
        shape = "Heart"
    elif lw < 1.22:
        shape = "Square" if jr >= 0.85 else "Round"
    else:
        shape = "Oval"
    return shape, {"length_width": lw, "jaw_cheek": jr, "forehead_cheek": fr}


def analyze_face(img):
    """img: PIL RGB image. Returns (result_dict, error_message)."""
    try:
        import mediapipe  # noqa: F401
    except Exception:
        return None, "The face-analysis library (mediapipe) is not installed on this server."
    src = img.copy()
    src.thumbnail((1024, 1024))
    arr = np.asarray(src.convert("RGB"))
    h, w = arr.shape[:2]
    try:
        norm = _get_landmarks(arr)
    except Exception as e:
        print("Face analysis error:", e)
        return None, ("The face-analysis model could not be loaded. Check the internet connection, "
                      "or place face_landmarker.task in the app folder.")
    if norm is None:
        return None, "No face was detected. Use a clear, well-lit, front-facing photo."
    pts = norm * np.array([w, h], dtype=np.float32)

    def d(a, b):
        return float(np.linalg.norm(pts[IDX[a]] - pts[IDX[b]]))

    length, cheek = d("top", "chin"), d("cheek_l", "cheek_r")
    jaw, fore = d("jaw_l", "jaw_r"), d("fore_l", "fore_r")
    if min(length, cheek, jaw, fore) <= 1:
        return None, "The face could not be measured. Please try another photo."
    shape, ratios = classify(length, cheek, jaw, fore)

    warnings = []
    ex, ey = pts[IDX["eye_r"]] - pts[IDX["eye_l"]]
    tilt = abs(float(np.degrees(np.arctan2(ey, ex))))
    if tilt > 12:
        warnings.append("The head looks tilted. Keep your head straight for a more accurate result.")
    left, right = d("nose", "cheek_l"), d("nose", "cheek_r")
    if abs(left - right) / max(left, right) > 0.25:
        warnings.append("The face is turned to one side. Face the camera directly for a more accurate result.")

    ann = src.convert("RGB")
    dr = ImageDraw.Draw(ann)
    lw_px = max(2, w // 300)
    for a, b, col in (("fore_l", "fore_r", (0, 229, 255)), ("cheek_l", "cheek_r", (179, 136, 255)),
                      ("jaw_l", "jaw_r", (0, 230, 118)), ("top", "chin", (255, 179, 0))):
        pa, pb = tuple(pts[IDX[a]]), tuple(pts[IDX[b]])
        dr.line([pa, pb], fill=col, width=lw_px)
        for p in (pa, pb):
            r = lw_px * 2
            dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)

    return {"shape": shape, "ratios": ratios, "warnings": warnings, "annotated": ann}, None