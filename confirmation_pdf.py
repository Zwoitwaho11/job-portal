"""
Creates the "Application Confirmation" PDF for CareerLink SA.
Written in plain Python (no extra libraries needed), using the built-in PDF fonts.
"""

# Character widths (per 1000 units) for ASCII 32-126 of the standard PDF fonts
_W = {
    "F1": [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556,
           556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278,
           500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469,
           556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500,
           278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584],
    "F2": [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556,
           556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278,
           556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584,
           556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556,
           333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584],
}

GREEN = (0.043, 0.365, 0.294)      # brand #0b5d4b
GOLD = (0.957, 0.706, 0.0)         # accent #f4b400
GREY = (0.45, 0.48, 0.47)
STATUS_COLOURS = {"Pending": (0.42, 0.46, 0.49), "Shortlisted": (0.05, 0.43, 0.99),
                  "Accepted": (0.10, 0.53, 0.33), "Rejected": (0.86, 0.21, 0.27)}


def _clean(text):
    """Keep only characters the built-in fonts can draw."""
    text = str(text or "-").replace("–", "-").replace("—", "-").replace("’", "'")
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in text)


def text_width(text, font, size):
    return sum(_W[font][ord(c) - 32] for c in _clean(text)) * size / 1000


def _fit(text, font, size, max_w):
    text = _clean(text)
    if text_width(text, font, size) <= max_w:
        return text
    while text and text_width(text + "...", font, size) > max_w:
        text = text[:-1]
    return text + "..."


class _Page:
    def __init__(self):
        self.ops = []

    def colour(self, rgb, stroke=False):
        self.ops.append("%.3f %.3f %.3f %s" % (*rgb, "RG" if stroke else "rg"))

    def text(self, x, y, s, font="F1", size=11, rgb=(0, 0, 0), align="left"):
        s = _clean(s)
        w = text_width(s, font, size)
        if align == "center":
            x -= w / 2
        elif align == "right":
            x -= w
        esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.colour(rgb)
        self.ops.append(f"BT /{font} {size} Tf {x:.2f} {y:.2f} Td ({esc}) Tj ET")

    def rect(self, x, y, w, h, fill=None, stroke=None, width=1, r=0):
        if fill:
            self.colour(fill)
        if stroke:
            self.colour(stroke, stroke=True)
        self.ops.append(f"{width} w")
        if r:
            k = 0.5523 * r
            self.ops.append(
                f"{x + r:.2f} {y:.2f} m {x + w - r:.2f} {y:.2f} l "
                f"{x + w - r + k:.2f} {y:.2f} {x + w:.2f} {y + r - k:.2f} {x + w:.2f} {y + r:.2f} c "
                f"{x + w:.2f} {y + h - r:.2f} l "
                f"{x + w:.2f} {y + h - r + k:.2f} {x + w - r + k:.2f} {y + h:.2f} {x + w - r:.2f} {y + h:.2f} c "
                f"{x + r:.2f} {y + h:.2f} l "
                f"{x + r - k:.2f} {y + h:.2f} {x:.2f} {y + h - r + k:.2f} {x:.2f} {y + h - r:.2f} c "
                f"{x:.2f} {y + r:.2f} l "
                f"{x:.2f} {y + r - k:.2f} {x + r - k:.2f} {y:.2f} {x + r:.2f} {y:.2f} c h")
        else:
            self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re")
        self.ops.append("B" if fill and stroke else "f" if fill else "S")

    def line(self, x1, y1, x2, y2, rgb, width=1):
        self.colour(rgb, stroke=True)
        self.ops.append(f"{width} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")


def _build_pdf(content, title):
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        f"<< /Length {len(content.encode('latin-1'))} >>\nstream\n{content}\nendstream",
        f"<< /Title ({_clean(title)}) /Producer (CareerLink SA) >>",
    ]
    out = "%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 7 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def application_pdf(info):
    """
    info keys: reference, name, email, position, company, job_type, location,
               submitted_date, submitted_time, status,
               optional interview: interview_when, interview_type, interview_location, interview_notes
    """
    p = _Page()
    L, R, CX = 50, 545, 297.5
    status = info.get("status") or "Pending"

    # Header
    top = 800
    p.text(CX, top - 18, "CAREERLINK SA", "F2", 22, GREEN, "center")
    p.text(CX, top - 38, "Student Job & Internship Portal", "F1", 11, GREY, "center")
    p.text(CX, top - 58, "APPLICATION CONFIRMATION", "F2", 12.5, GREEN, "center")
    p.line(L, top - 72, R, top - 72, (0.85, 0.88, 0.87), 0.8)

    # Badge
    badge = "SUBMITTED SUCCESSFULLY"
    bw = text_width(badge, "F2", 9.5) + 38
    p.rect(CX - bw / 2, top - 103, bw, 22, fill=(0.10, 0.62, 0.33), r=11)
    bx = CX - bw / 2 + 13
    p.line(bx, top - 92, bx + 3.5, top - 96, (1, 1, 1), 1.8)
    p.line(bx + 3.5, top - 96, bx + 10, top - 87, (1, 1, 1), 1.8)
    p.text(CX + 8, top - 95.5, badge, "F2", 9.5, (1, 1, 1), "center")
    p.line(L, top - 118, R, top - 118, GOLD, 2)

    # Details box
    rows = [
        ("Application Reference:", info["reference"]),
        ("Applicant Name:", info["name"]),
        ("Email Address:", info["email"]),
        ("Position:", info["position"]),
        ("Company:", info["company"]),
        ("Opportunity Type:", f'{info["job_type"]} - {info["location"]}'),
        ("Submission Date:", info["submitted_date"]),
        ("Submission Time:", info["submitted_time"]),
    ]
    row_h = 27
    box_top = top - 140
    box_h = row_h * (len(rows) + 1) + 26
    p.rect(L, box_top - box_h, R - L, box_h, fill=(0.965, 0.973, 0.976), stroke=(0.9, 0.91, 0.92), width=0.6, r=6)
    y = box_top - 30
    for i, (label, value) in enumerate(rows):
        p.text(L + 22, y, label, "F2", 10.5, GREEN)
        p.text(R - 22, y, _fit(value, "F1", 10.5, 300), "F1", 10.5, (0.1, 0.1, 0.1), "right")
        if i < len(rows) - 1:
            p.line(L + 18, y - 10, R - 18, y - 10, (0.88, 0.9, 0.9), 0.6)
        y -= row_h
    p.line(L + 18, y + 17, R - 18, y + 17, GOLD, 1.2)
    p.text(L + 22, y, "Status:", "F2", 11, GREEN)
    p.text(R - 22, y, status.upper(), "F2", 11, STATUS_COLOURS.get(status, GREEN), "right")
    y = box_top - box_h - 22

    # Interview details (only when an interview was scheduled)
    if info.get("interview_when"):
        iv_rows = [("Date & Time:", info["interview_when"]),
                   ("Interview Type:", info.get("interview_type")),
                   ("Venue / Link:", info.get("interview_location"))]
        if info.get("interview_notes"):
            iv_rows.append(("Notes:", info["interview_notes"]))
        h = 36 + 22 * len(iv_rows)
        p.rect(L, y - h, R - L, h, fill=(0.91, 0.95, 1.0), stroke=(0.05, 0.43, 0.99), width=0.8, r=6)
        p.text(L + 22, y - 22, "INTERVIEW INVITATION", "F2", 11, (0.05, 0.3, 0.7))
        yy = y - 44
        for label, value in iv_rows:
            p.text(L + 22, yy, label, "F2", 10, (0.05, 0.3, 0.7))
            p.text(R - 22, yy, _fit(value, "F1", 10, 330), "F1", 10, (0.1, 0.1, 0.1), "right")
            yy -= 22
        y -= h + 22

    # Important note
    note_h = 70
    p.rect(L, y - note_h, R - L, note_h, fill=(0.97, 0.95, 0.88))
    p.rect(L, y - note_h, 4, note_h, fill=GOLD)
    p.text(CX, y - 22, "Important: Please keep this confirmation for your records.", "F2", 10, GREEN, "center")
    p.text(CX, y - 39, "This document serves as proof of your application on CareerLink SA.", "F1", 10,
           (0.15, 0.15, 0.15), "center")
    p.text(CX, y - 56, "Note: You will be notified by email and on your dashboard when your status changes.",
           "F1", 9, GREY, "center")
    y -= note_h + 22

    # Footer
    p.line(L, y, R, y, (0.88, 0.9, 0.9), 0.6)
    p.text(CX, y - 18, "CAREERLINK SA  -  CONNECTING STUDENTS WITH OPPORTUNITIES", "F1", 8.5, GREY, "center")
    p.text(CX, y - 31, f'Generated on {info.get("generated", "")}', "F1", 7.5, GREY, "center")

    # Page border
    p.rect(30, y - 46, 535, 812 - (y - 46), stroke=GREEN, width=1.2, r=8)
    p.text(CX, 30, "Page 1 of 1", "F1", 8, GREY, "center")

    return _build_pdf("\n".join(p.ops), f'Application Confirmation {info["reference"]}')
