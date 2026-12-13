"""Rebuild the synthetic field sheet used in the retrieval exercise."""

from pathlib import Path
from io import BytesIO
from PIL import Image, ImageDraw
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

folder = Path(__file__).resolve().parent
c = Canvas(str(folder / "north-pier.pdf"), pagesize=(612, 792), invariant=True)
c.setTitle("North Pier station | field reference")


def label(x, y, text, size=12, font="Helvetica", color="#23463d"):
    c.setFillColor(color)
    c.setFont(font, size)
    c.drawString(x, y, text)


label(48, 733, "OPERATIONS REFERENCE", 11, "Helvetica-Bold")
label(48, 684, "North Pier field station", 30, "Times-Bold")
label(48, 646, "The North Pier station logs water temperature at a fixed intake.")
label(
    48,
    624,
    "Its service identifier is NP-417. Samples are written to the local logger.",
)
label(48, 565, "Operating settings", 21, "Times-Bold")
rows = [
    ("Parameter", "Documented value"),
    ("Sampling interval", "9 minutes"),
    ("Battery reserve", "18 hours"),
    ("Sensor immersion depth", "2.4 metres"),
    ("Calibration cycle", "45 days"),
]
for i, (a, b) in enumerate(rows):
    y = 518 - i * 34
    c.setFillColor("#e1ebe4" if i == 0 else "#f6f8f4")
    c.rect(48, y - 9, 516, 33, fill=1, stroke=0)
    for x, text in [(58, a), (331, b)]:
        label(x, y, text, 12, "Helvetica-Bold" if i == 0 else "Helvetica")
    c.setStrokeColor("#aab9af")
    c.line(48, y - 10, 564, y - 10)
image = Image.new("RGB", (1000, 260), "#edf2eb")
d = ImageDraw.Draw(image)
d.rectangle((0, 127, 1000, 260), fill="#b5d4d4")
d.rectangle((125, 90, 660, 107), fill="#765f4f")
for x in [180, 550]:
    d.rectangle((x, 105, x + 17, 240), fill="#867362")
d.rectangle((535, 42, 614, 90), fill="#53715d")
d.line((588, 90, 588, 190), fill="#324f49", width=5)
d.ellipse((576, 180, 600, 209), fill="#2a655d")
buf = BytesIO()
image.save(buf, format="PNG")
buf.seek(0)
c.drawImage(ImageReader(buf), 48, 170, 516, 134)
label(
    48, 147, "Intake schematic. The probe hangs beneath the outer end of the pier.", 11
)
label(48, 67, "Synthetic field sheet for retrieval testing", 10)
label(540, 67, "1 / 1", 10)
c.save()
