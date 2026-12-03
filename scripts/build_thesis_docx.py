"""รวมร่างบทที่ 1-5 และคู่มือใน docs/ เป็นเล่ม Word ไฟล์เดียว (เล่มโปรเจค/เล่มปริญญานิพนธ์_ร่างรวม.docx)

ไฟล์ผลลัพธ์อยู่ในโฟลเดอร์ เล่มโปรเจค/ ซึ่งไม่ขึ้น GitHub
รัน:  .venv\\Scripts\\python.exe scripts\\build_thesis_docx.py
ต้องติดตั้งก่อน:  .venv\\Scripts\\python.exe -m pip install python-docx pythainlp
แก้เนื้อหาที่ไฟล์ .md แล้วรันใหม่ จากนั้นเปิดใน Word แล้วอัปเดตสารบัญ (คลิกขวา > Update Field)
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = ROOT / "เล่มโปรเจค" / "เล่มปริญญานิพนธ์_ร่างรวม.docx"
FONT = "TH SarabunPSK"
SHOT = DOCS / "screenshots"

CHAPTERS = [
    (1, "บทนำ", ["บทที่1_บทนำ_ร่าง.md"]),
    (2, "เอกสารและงานวิจัยที่เกี่ยวข้อง", ["บทที่2_เอกสารและงานวิจัยที่เกี่ยวข้อง_ร่าง.md"]),
    (3, "วิธีดำเนินการวิจัย", ["บทที่3_วิธีดำเนินการ_ส่วนข้อมูลและแบบจำลอง_ร่าง.md",
                               "บทที่3_ส่วนการวางแผนจัดซื้อ_ร่าง.md", "บทที่3_ส่วนเว็บแอป_ร่าง.md"]),
    (4, "ผลการดำเนินงาน", ["บทที่4_ผลการพยากรณ์_ร่าง.md", "บทที่4_ผลการจัดซื้อและทดลองใช้ระบบ_ร่าง.md"]),
    (5, "สรุปผล อภิปรายผล และข้อเสนอแนะ", ["บทที่5_สรุปผล_ร่าง.md"]),
]

# รูปที่แทรกท้ายหัวข้อ (ขึ้นต้นด้วยข้อความหัวข้อ) -> [(ไฟล์, คำบรรยาย)]
FIGURES = {
    "3.9 ": [(ROOT / "outputs/05_error_analysis/fig_lightgbm_importance.png", "ความสำคัญของตัวแปรใน LightGBM (ชุดตรวจสอบ)")],
    "3.20 ": [(SHOT / "01_dashboard.png", "หน้าหลักของเว็บแอป StockSight")],
    "4.4 ": [(ROOT / "outputs/06_test/fig_test_mase_by_dept.png", "MASE รายหมวดย่อยบนชุดทดสอบ")],
    "4.5 ": [(ROOT / "outputs/06_test/fig_test_mae_by_horizon.png", "MAE ตามระยะพยากรณ์วันที่ 1–14 บนชุดทดสอบ")],
    "4.7 ": [(ROOT / "outputs/06_test/fig_test_forecast_examples.png", "ตัวอย่างยอดจริงเทียบค่าพยากรณ์บนชุดทดสอบ")],
    "4.10 ": [(ROOT / "outputs/08_purchase_test/fig_cost_breakdown.png", "องค์ประกอบต้นทุนการจัดซื้อแยกตามสถานการณ์และวิธี")],
    "4.12 ": [(ROOT / "outputs/08_purchase_test/fig_space_used.png", "พื้นที่จัดเก็บที่ใช้รายวันในสถานการณ์พื้นที่เก็บจำกัด")],
}
MANUAL_SHOTS = {"หน้าหลัก": "01_dashboard", "พยากรณ์ยอดขาย": "02_forecast", "จัดการสินค้า": "03_inventory",
                "วางแผนจัดซื้อ": "04_planning", "อัปโหลดข้อมูล": "05_upload", "รายงาน": "06_reports",
                "การตั้งค่า": "07_settings"}


def set_font(run, size=16, bold=None, mono=False):
    name = "Consolas" if mono else FONT
    run.font.name = name
    run.font.size = Pt(size if not mono else 11)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), name)
    fonts.set(qn("w:hint"), "cs")
    if rpr.find(qn("w:lang")) is None:
        lg = OxmlElement("w:lang")
        lg.set(qn("w:bidi"), "th-TH")
        rpr.append(lg)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int((size if not mono else 11) * 2)))
    rpr.append(szcs)
    if bold is not None:
        run.bold = bold
        b = OxmlElement("w:bCs")
        if not bold:
            b.set(qn("w:val"), "0")
        rpr.append(b)
    order = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "color", "sz", "szCs", "lang"]
    kids = sorted(list(rpr), key=lambda e: order.index(e.tag.split("}")[1]) if e.tag.split("}")[1] in order else 5)
    for k in kids:
        rpr.remove(k)
        rpr.append(k)


try:  # ใส่จุดตัดคำที่มองไม่เห็น (U+200B) ระหว่างคำไทย ให้ Word ตัดบรรทัดได้ทุกเครื่อง
    from pythainlp.tokenize import word_tokenize

    _THAI = re.compile(r"[฀-๿]+")

    def thai_breaks(text):
        return _THAI.sub(lambda m: "​".join(word_tokenize(m.group(0), engine="newmm")), text)
except ImportError:
    def thai_breaks(text):
        return text


INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")


def add_inline(p, text, size=16, bold=False):
    text = thai_breaks(text.replace("\\|", "|"))
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            set_font(p.add_run(part[2:-2]), size, True)
        elif part.startswith("`"):
            set_font(p.add_run(part[1:-1]), size, bold)
        elif part.startswith("*") and len(part) > 2:
            r = p.add_run(part[1:-1])
            set_font(r, size, bold)
            r.italic = True
        else:
            set_font(p.add_run(part), size, bold)


def para(doc, text="", size=16, bold=False, align=None, indent_first=True, space_after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.0
    if indent_first:
        pf.first_line_indent = Cm(1.27)
    if align is not None:
        p.alignment = align
    if text:
        add_inline(p, text, size, bold)
    return p


def heading(doc, text, level):
    p = doc.add_paragraph(style=f"Heading {level}" if level else None)
    p.paragraph_format.space_before = Pt(12 if level > 0 else 0)
    p.paragraph_format.space_after = Pt(6)
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_inline(p, text, {0: 20, 1: 18, 2: 16, 3: 16}[level], True)
    for r in p.runs:
        r.font.color.rgb = None
    return p


class Counter:
    def __init__(self):
        self.chapter = 0
        self.fig = 0


def figure(doc, path, caption, cnt, width_cm=15):
    if not Path(path).exists():
        para(doc, f"[ไม่พบรูป {Path(path).name}]")
        return
    cnt.fig += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    label = f"ภาพที่ {cnt.chapter}.{cnt.fig}" if isinstance(cnt.chapter, int) else f"ภาพที่ {cnt.chapter}.{cnt.fig}"
    c = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, indent_first=False, space_after=6)
    set_font(c.add_run(label + " "), 16, True)
    set_font(c.add_run(caption), 16)


def table(doc, rows):
    cells = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    weight = [max(9, min(40, max(len(r[j]) if j < len(r) else 0 for r in cells))) for j in range(ncol)]
    widths = [Cm(14.6 * w / sum(weight)) for w in weight]
    t.autofit = False
    for i, r in enumerate(cells):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.width = widths[j]
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            add_inline(cell.paragraphs[0], r[j] if j < len(r) else "", 14, i == 0)
    para(doc, "", indent_first=False)


def render(doc, lines, cnt, skip_h1=True, manual=False):
    i, n = 0, len(lines)
    skipping = False
    while i < n:
        if isinstance(lines[i], tuple):
            figure(doc, lines[i][1][0], lines[i][1][1], cnt)
            i += 1
            continue
        line = lines[i].rstrip("\n")
        s = line.strip()
        if s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            title = s[level:].strip()
            if title.startswith("ยังต้องเพิ่ม") or title.startswith("เอกสารอ้างอิงของบทนี้"):
                skipping = True
                i += 1
                continue
            skipping = False
            if level == 1:
                i += 1
                if not skip_h1:
                    heading(doc, title, 1)
                continue
            shot = None
            if manual and "[ภาพ]" in title:
                title = title.replace("[ภาพ]", "").strip()
                key = re.sub(r"^[\d.]+\s*", "", title)
                shot = MANUAL_SHOTS.get(key)
            heading(doc, title, min(level - 1, 3))
            if shot:
                figure(doc, SHOT / f"{shot}.png", f"หน้า{key}", cnt, 14)
            for prefix, figs in FIGURES.items():
                if not manual and title.startswith(prefix):
                    pending = figs
                    # แทรกรูปท้ายหัวข้อ: หาบรรทัดหัวข้อถัดไป
                    j = i + 1
                    while j < n and not (isinstance(lines[j], str) and lines[j].lstrip().startswith("## ")):
                        j += 1
                    lines[j:j] = [("__FIG__", f) for f in pending]
                    n = len(lines)
            i += 1
            continue
        if skipping:
            i += 1
            continue
        if s.startswith(">"):
            block = []
            while i < n and isinstance(lines[i], str) and lines[i].strip().startswith(">"):
                block.append(lines[i].strip()[1:].strip())
                i += 1
            if not any("หมายเหตุสำหรับผู้จัดทำ" in b or b.startswith("ในเล่มให้") or b.startswith("แทรกภาพ") for b in block):
                for b in block:
                    para(doc, b.lstrip("- "), indent_first=False)
            continue
        if s.startswith("```"):
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                p = para(doc, "", indent_first=False)
                set_font(p.add_run(lines[i].rstrip("\n")), mono=True)
                i += 1
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < n and isinstance(lines[i], str) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            table(doc, rows)
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", line)
        if m:
            depth = len(m.group(1)) // 2
            marker = "•" if m.group(2) in "-*" else m.group(2)
            p = para(doc, "", indent_first=False)
            p.paragraph_format.left_indent = Cm(1.27 + 0.9 * depth)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            set_font(p.add_run(marker + " "), 16)
            add_inline(p, m.group(3))
            i += 1
            continue
        if s:
            para(doc, s)
        i += 1


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def toc(doc):
    p = doc.add_paragraph()
    r = p.add_run()
    for tag, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
            r._r.append(e)
            if tag == "separate":
                t = OxmlElement("w:t")
                t.text = "คลิกขวาที่นี่ แล้วเลือก Update Field เพื่อสร้างสารบัญ"
                r._r.append(t)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
            r._r.append(e)


def references():
    src = (DOCS / "บทที่2_เอกสารและงานวิจัยที่เกี่ยวข้อง_ร่าง.md").read_text(encoding="utf-8")
    sec = src.split("## เอกสารอ้างอิงของบทนี้", 1)[1]
    refs = [l.strip()[2:] for l in sec.splitlines() if l.strip().startswith("- ")]
    return sorted(refs, key=lambda r: r.lower())


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin, sec.top_margin, sec.right_margin, sec.bottom_margin = Cm(3.81), Cm(3.81), Cm(2.54), Cm(2.54)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(16)
    st.element.rPr.rFonts.set(qn("w:cs"), FONT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    lang = OxmlElement("w:lang")  # ให้ Word ตัดคำภาษาไทยถูกต้อง
    lang.set(qn("w:val"), "en-US")
    lang.set(qn("w:bidi"), "th-TH")
    st.element.rPr.append(lang)
    for dl in doc.styles.element.iter(qn("w:lang")):
        dl.set(qn("w:bidi"), "th-TH")
    for lv in (1, 2, 3):
        hs = doc.styles[f"Heading {lv}"]
        hs.font.name, hs.font.size, hs.font.bold = FONT, Pt({1: 18, 2: 16, 3: 16}[lv]), True
        hs.font.color.rgb = RGBColor(0, 0, 0)
        hs.font.italic = False
        rf = hs.element.rPr.rFonts
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            rf.attrib.pop(qn(a), None)
    cnt = Counter()

    # ปก
    for _ in range(4):
        para(doc, indent_first=False)
    para(doc, "การพัฒนาเว็บแอปพลิเคชันสำหรับพยากรณ์ยอดขายและสนับสนุนการวางแผนจัดซื้อสินค้าสำหรับร้านค้าปลีก",
         20, True, WD_ALIGN_PARAGRAPH.CENTER, False, 6)
    para(doc, "Development of a Web Application for Sales Forecasting and Purchase Planning Support for Retail Stores",
         18, True, WD_ALIGN_PARAGRAPH.CENTER, False)
    for _ in range(6):
        para(doc, indent_first=False)
    para(doc, "นายพณัฐพนธ์ สบายแท้", 18, True, WD_ALIGN_PARAGRAPH.CENTER, False)
    for _ in range(6):
        para(doc, indent_first=False)
    for t in ("ปริญญานิพนธ์นี้เป็นส่วนหนึ่งของการศึกษาตามหลักสูตร", "ภาควิชาคอมพิวเตอร์ศึกษา คณะครุศาสตร์อุตสาหกรรม",
              "มหาวิทยาลัยเทคโนโลยีพระจอมเกล้าพระนครเหนือ", "ปีการศึกษา 2569"):
        para(doc, t, 18, True, WD_ALIGN_PARAGRAPH.CENTER, False)
    page_break(doc)

    # บทคัดย่อ
    heading(doc, "บทคัดย่อ", 0)
    for t in (
        "ปริญญานิพนธ์นี้มีวัตถุประสงค์เพื่อพัฒนาและเปรียบเทียบแบบจำลองพยากรณ์ยอดขายรายวันล่วงหน้า 14 วัน พัฒนาเว็บแอปพลิเคชันที่นำผลพยากรณ์มาสนับสนุนการวางแผนจัดซื้อ และประเมินผลการจัดซื้อเทียบกับการสั่งซื้อแบบรอบคงที่ทุก 7 วัน โดยใช้ยอดขายจริงของสินค้า 14 รายการจากร้าน CA_1 ในชุดข้อมูล Walmart M5 ครอบคลุม 7 หมวดย่อย",
        "ผู้จัดทำพัฒนาแบบจำลองร่วมหลายสินค้า 2 แบบจำลอง คือ LightGBM และ Ridge Regression ด้วยตัวแปรจากยอดขายย้อนหลังและปฏิทิน แบ่งข้อมูลตามลำดับเวลาและตรึงแบบจำลองก่อนเปิดชุดทดสอบ ผลบนชุดทดสอบพบว่า LightGBM มีค่า MAE 1.006 และ MASE 0.956 ลดความคลาดเคลื่อนจากวิธีพื้นฐานได้ร้อยละ 20 และใช้กับสินค้าที่ไม่ได้ฝึกได้ (MASE 0.898) ส่วน Ridge มี MAE ต่ำกว่าเล็กน้อยแต่พยากรณ์ต่ำกว่าจริงอย่างเป็นระบบ",
        "ระบบวางแผนจัดซื้อใช้โปรแกรมเชิงเส้นจำนวนเต็มผสมแบบเลื่อนช่วงเวลา เลือกผู้จำหน่าย วันสั่ง และจำนวนสั่งให้ต้นทุนรวม 4 ส่วนต่ำสุด ภายใต้จำนวนสั่งซื้อขั้นต่ำและความจุพื้นที่เก็บ ผลการจำลอง 143 วันพบว่า LightGBM ร่วมกับวิธีที่พัฒนาให้ต้นทุนรวมต่ำกว่าการสั่งทุก 7 วันร้อยละ 1.5, 11.6 และ 0.1 ในสถานการณ์ปกติ พื้นที่เก็บจำกัด และค่าขนส่งสูง ตามลำดับ และมีสินค้าขาดน้อยกว่าในทุกสถานการณ์ เว็บแอปที่พัฒนาผ่านการทดสอบตามกรณีใช้งานทั้ง 30 กรณี",
    ):
        para(doc, t)
    para(doc, "")
    para(doc, "**คำสำคัญ:** การพยากรณ์ยอดขาย, LightGBM, การวางแผนจัดซื้อ, โปรแกรมเชิงเส้นจำนวนเต็มผสม, เว็บแอปพลิเคชัน", indent_first=False)
    page_break(doc)
    heading(doc, "Abstract", 0)
    for t in (
        "This project develops and compares models for forecasting daily retail sales 14 days ahead, builds a web application that uses the forecasts to support purchase planning, and evaluates the resulting purchasing decisions against a fixed seven-day review policy. Real daily sales of 14 items from store CA_1 of the Walmart M5 dataset, covering seven departments, were used.",
        "Two global models, LightGBM and Ridge Regression, were trained on lagged sales and calendar features with a time-ordered split, and were frozen before the final test period was opened. On the test set, LightGBM achieved an MAE of 1.006 and a MASE of 0.956, about 20% better than the seasonal naive baseline, and it generalized to unseen items (MASE 0.898). Ridge had a slightly lower MAE but systematically under-forecast demand.",
        "Purchase plans were produced by a rolling-horizon mixed-integer linear program that selects suppliers, order days and quantities to minimize purchase, shipping, holding and shortage costs subject to minimum order quantities and storage capacity. In a 143-day simulation, LightGBM with the optimizer reduced total cost relative to the seven-day policy by 1.5%, 11.6% and 0.1% in the normal, limited-space and high-shipping-cost scenarios, with fewer stockouts in every scenario. The web application passed all 30 use-case tests.",
    ):
        para(doc, t)
    para(doc, "")
    para(doc, "**Keywords:** sales forecasting, LightGBM, purchase planning, mixed-integer linear programming, web application", indent_first=False)
    page_break(doc)
    heading(doc, "กิตติกรรมประกาศ", 0)
    para(doc, "[ผู้จัดทำเขียนขอบคุณอาจารย์ที่ปรึกษา อาจารย์ พนเมษ ญาณฐิติรัตน์ และผู้ที่เกี่ยวข้อง]")
    page_break(doc)
    heading(doc, "สารบัญ", 0)
    toc(doc)

    for no, title, files in CHAPTERS:
        doc.add_section(WD_SECTION.NEW_PAGE)
        cnt.chapter, cnt.fig = no, 0
        heading(doc, f"บทที่ {no}", 0)
        heading(doc, title, 0)
        for f in files:
            lines = (DOCS / f).read_text(encoding="utf-8").splitlines()
            render(doc, lines, cnt)

    doc.add_section(WD_SECTION.NEW_PAGE)
    heading(doc, "บรรณานุกรม", 0)
    for r in references():
        p = para(doc, "", indent_first=False, space_after=4)
        p.paragraph_format.left_indent = Cm(1.27)
        p.paragraph_format.first_line_indent = Cm(-1.27)
        add_inline(p, r)

    doc.add_section(WD_SECTION.NEW_PAGE)
    cnt.chapter, cnt.fig = "ก", 0
    heading(doc, "ภาคผนวก ก", 0)
    heading(doc, "คู่มือการใช้งาน", 0)
    render(doc, (DOCS / "คู่มือการใช้งาน.md").read_text(encoding="utf-8").splitlines(), cnt, manual=True)

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
