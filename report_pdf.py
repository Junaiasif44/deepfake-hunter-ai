# report_pdf.py - builds the PDF scan report
import io
from fpdf import FPDF

COLORS = {"FAKE": (220, 38, 38), "REAL": (22, 163, 74), "UNCERTAIN": (217, 119, 6)}
TITLES = {"FAKE": "Likely AI-Generated or Fake", "REAL": "Likely Authentic", "UNCERTAIN": "Inconclusive"}


def _t(s, limit=None):
    s = str(s if s is not None else "")
    if limit:
        s = s[:limit]
    return s.encode("latin-1", "replace").decode("latin-1")


def _jpeg(img, max_side=700):
    im = img.copy().convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    buf.seek(0)
    return buf


def build_pdf(user, scan, img, overlay=None):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_fill_color(15, 22, 48)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_xy(12, 8)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "Deepfake Hunter 2.0 - Scan Report")
    pdf.set_xy(12, 18)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(170, 179, 217)
    pdf.cell(0, 6, _t(f"Generated {scan['time']}"))

    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(12, 34)
    pdf.set_font("Helvetica", "", 10)
    for k, v in (("User", user["email"]), ("File", scan["name"]),
                 ("Dimensions", f"{scan['dims'][0]} x {scan['dims'][1]} px"),
                 ("File size", f"{round(scan['size'] / 1024)} KB")):
        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(32, 6, k)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, _t(v, 90), new_x="LMARGIN", new_y="NEXT")

    v = scan["verdict"]
    col = COLORS.get(v, (80, 80, 80))
    pdf.ln(3)
    y = pdf.get_y()
    pdf.set_fill_color(*col)
    pdf.rect(12, y, 186, 22, "F")
    pdf.set_xy(16, y + 3)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(120, 8, _t(TITLES.get(v, v)))
    pdf.set_xy(16, y + 12)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(120, 7, _t(f"Verdict: {v}"))
    pdf.set_xy(140, y + 5)
    pdf.set_font("Helvetica", "B", 22)
    pdf.cell(54, 12, _t(f"{round(scan['fake_prob'] * 100, 1)}% fake"), align="R")
    pdf.set_y(y + 28)

    pdf.set_text_color(30, 41, 59)
    imgs = [("Uploaded image", img)] + ([("ELA heat overlay", overlay)] if overlay is not None else [])
    y = pdf.get_y()
    x = 12
    for title, im in imgs:
        pdf.set_xy(x, y)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(88, 6, title)
        w, h = im.size
        box_w, box_h = 88, 70
        scale = min(box_w / w, box_h / h)
        pdf.image(_jpeg(im), x=x, y=y + 7, w=w * scale, h=h * scale)
        x += 98
    pdf.set_y(y + 82)

    def heading(text):
        pdf.set_x(12)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(15, 22, 48)
        pdf.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)

    heading("Model scores")
    for p in scan["preds"]:
        pdf.set_x(14)
        pdf.cell(0, 6, _t(f"- {p['label']}: {round(p['score'] * 100, 2)}%"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    heading("Forensic indicators")
    for _, text in scan["signals"]:
        pdf.set_x(14)
        pdf.multi_cell(182, 5.5, _t("- " + text, 300), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.set_x(14)
    pdf.cell(0, 6, _t(f"Average ELA level: {scan['ela_mean']}"), new_x="LMARGIN", new_y="NEXT")

    if scan.get("gemini"):
        pdf.ln(2)
        heading("Gemini second opinion")
        pdf.set_x(14)
        pdf.multi_cell(182, 5.5, _t(scan["gemini"], 2500), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_x(12)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(186, 5, "Note: AI detection is not guaranteed to be accurate. Use this report as an indication, not as definitive evidence.",
                   new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())