import os
import re

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\security_proposal"
SRC = os.path.join(BASE, "arch_proposal.html")
OUT_DOCX = os.path.join(BASE, "工厂安全帽与离岗检测专项方案_架构稿_V0.1.docx")

CN_BODY = "宋体"
CN_HEAD = "微软雅黑"
LATIN_BODY = "Times New Roman"
LATIN_HEAD = "微软雅黑"

C_DARK = RGBColor(0x0F, 0x2D, 0x4A)
C_BLUE = RGBColor(0x2B, 0x6C, 0xB0)
C_TEXT = RGBColor(0x1F, 0x29, 0x33)
C_GRAY = RGBColor(0x6B, 0x7C, 0x8C)

CONTENT_W = 16.6  # cm


# ---------------------------------------------------------------- 基础工具
def set_run_font(run, cn, latin, size=None, bold=None, color=None, italic=None):
    run.font.name = latin
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), cn)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)


def set_style_font(style, cn, latin, size, bold=False, color=None):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), cn)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)


def shade(el, fill):
    tbl_pr = el.get_or_add_tcPr() if hasattr(el, "get_or_add_tcPr") else el
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tbl_pr.append(shd)


def cell_shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def cell_margins(table, top=15, left=80, bottom=15, right=80):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def fixed_layout(table):
    tbl_pr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)


def spacer(doc, n=1, size=6):
    for _ in range(n):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run("")
        r.font.size = Pt(size)


def table_borders(table, color="D8E1EA", sz=6):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tbl_pr.append(borders)


def cell_borders(cell, left=None, others="nil"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        if side == "left" and left:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(left[0]))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), left[1])
        else:
            el.set(qn("w:val"), others)
            el.set(qn("w:sz"), "0")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "auto")
        borders.append(el)
    tc_pr.append(borders)


def para_bottom_border(p, color="12324F", sz=12):
    p_pr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    bdr.append(bottom)
    p_pr.append(bdr)


def para_top_border(p, color="12324F", sz=12):
    p_pr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), str(sz))
    top.set(qn("w:space"), "6")
    top.set(qn("w:color"), color)
    bdr.append(top)
    p_pr.append(bdr)


def add_field(par, instr, placeholder="1", cn=CN_BODY, size=9, color=C_GRAY):
    r = par.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r._r.append(fc)
    set_run_font(r, cn, LATIN_BODY, size, color=color)

    r = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    r._r.append(it)
    set_run_font(r, cn, LATIN_BODY, size, color=color)

    r = par.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "separate")
    r._r.append(fc)
    set_run_font(r, cn, LATIN_BODY, size, color=color)

    r = par.add_run(placeholder)
    set_run_font(r, cn, LATIN_BODY, size, color=color)

    r = par.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "end")
    r._r.append(fc)
    set_run_font(r, cn, LATIN_BODY, size, color=color)


def header_row_repeat(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def text_of(node):
    return re.sub(r"\s+", " ", node.get_text()).strip()


# ---------------------------------------------------------------- 行内渲染
def add_inline(par, node, size=10.5, cn=CN_BODY, latin=LATIN_BODY, color=C_TEXT, bold=False):
    if isinstance(node, NavigableString):
        txt = re.sub(r"\s+", " ", str(node))
        if txt.strip() == "":
            return
        r = par.add_run(txt)
        set_run_font(r, cn, latin, size, bold=bold, color=color)
        return

    if not isinstance(node, Tag):
        return

    name = node.name.lower()
    if name == "br":
        par.add_run().add_break()
        return

    is_bold = bold or name in ("b", "strong")
    if name == "code":
        r = par.add_run(node.get_text())
        set_run_font(r, "Consolas", "Consolas", size - 0.8, color=RGBColor(0x24, 0x3B, 0x53))
        return

    for child in node.children:
        add_inline(par, child, size=size, cn=cn, latin=latin, color=color, bold=is_bold)


# ---------------------------------------------------------------- 表格
def pct_widths(th_nodes):
    out = []
    for th in th_nodes:
        style = th.get("style", "") or ""
        m = re.search(r"width:\s*([\d.]+)%", style)
        out.append(float(m.group(1)) if m else None)
    return out


def add_table(doc, node):
    thead = node.find("thead")
    tbody = node.find("tbody")
    head_rows = thead.find_all("tr") if thead else []
    body_rows = tbody.find_all("tr") if tbody else []

    header_cells = head_rows[0].find_all(["th", "td"]) if head_rows else []
    ncol = len(header_cells)
    if ncol == 0:
        return

    widths = pct_widths(header_cells)
    known = [w for w in widths if w]
    if not known:
        widths = [100.0 / ncol] * ncol
    else:
        missing = [i for i, w in enumerate(widths) if not w]
        rest = max(100.0 - sum(known), 4.0) / len(missing) if missing else 0
        widths = [w if w else rest for w in widths]
        total = sum(widths)
        widths = [w * 100.0 / total for w in widths]

    table = doc.add_table(rows=0, cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    fixed_layout(table)
    table_borders(table)
    cell_margins(table, top=5, bottom=5)
    col_cm = [CONTENT_W * w / 100.0 for w in widths]
    for i, w in enumerate(col_cm):
        table.columns[i].width = Cm(w)

    hr = table.add_row()
    cant_split(hr)
    header_row_repeat(hr)
    for i, th in enumerate(header_cells):
        cell = hr.cells[i]
        cell.width = Cm(col_cm[i])
        cell_shade(cell, "E9F1F8")
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.06
        p.paragraph_format.keep_with_next = True
        add_inline(p, th, size=9, cn=CN_HEAD, latin=LATIN_HEAD, color=C_DARK, bold=True)

    for idx, tr in enumerate(body_rows):
        cells = tr.find_all(["td", "th"])
        row = table.add_row()
        cant_split(row)
        for i in range(ncol):
            cell = row.cells[i]
            cell.width = Cm(col_cm[i])
            if idx % 2 == 1:
                cell_shade(cell, "FAFCFE")
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            if i < len(cells):
                add_inline(p, cells[i], size=9)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.line_spacing = 0.4


# ---------------------------------------------------------------- 提示框 / 代码块
def add_box(doc, label, node, fill="F4F8FC", bar="2B6CB0"):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cant_split(table.rows[0])
    cell = table.rows[0].cells[0]
    cell.width = Cm(CONTENT_W)
    cell_shade(cell, fill)
    cell_borders(cell, left=(24, bar))
    cell_margins(table, top=90, left=170, bottom=90, right=170)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.4
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if label:
        r = p.add_run(label + "  ")
        set_run_font(r, CN_HEAD, LATIN_HEAD, 9.5, bold=True, color=C_DARK)
    for child in node.children:
        if isinstance(child, Tag) and "lab" in (child.get("class") or []):
            continue
        add_inline(p, child, size=9.5)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 0.4


def add_code(doc, raw):
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cant_split(table.rows[0])
    cell = table.rows[0].cells[0]
    cell.width = Cm(CONTENT_W)
    cell_shade(cell, "F7F9FB")
    cell_borders(cell)
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is not None:
        for el in borders:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), "DFE7EF")
    cell_margins(table, top=100, left=140, bottom=100, right=140)

    lines = raw.split("\n")
    first = True
    for line in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.35
        r = p.add_run(line if line.strip() else " ")
        set_run_font(r, "Consolas", "Consolas", 8.4, color=RGBColor(0x24, 0x3B, 0x53))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 0.4


# ---------------------------------------------------------------- 架构图
def add_arch(doc, arch):
    for row in arch.select(".arch-row"):
        items = row.find_all(["div"], recursive=False)
        items = [d for d in items if "node" in (d.get("class") or []) or "arrow" in (d.get("class") or [])]
        if not items:
            continue
        n = len(items)
        widths = []
        for d in items:
            widths.append(0.55 if "arrow" in (d.get("class") or []) else None)
        remaining = CONTENT_W - sum(w for w in widths if w)
        node_count = sum(1 for w in widths if w is None)
        widths = [w if w else remaining / node_count for w in widths]

        table = doc.add_table(rows=1, cols=n)
        table.autofit = False
        fixed_layout(table)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, w in enumerate(widths):
            table.columns[i].width = Cm(w)
        for i, d in enumerate(items):
            cell = table.rows[0].cells[i]
            cell.width = Cm(widths[i])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            classes = d.get("class") or []
            if "arrow" in classes:
                r = p.add_run(d.get_text(strip=True) or "→")
                set_run_font(r, CN_HEAD, LATIN_HEAD, 12, bold=True, color=C_BLUE)
                cell_borders(cell)
                tc_pr = cell._tc.get_or_add_tcPr()
                b = tc_pr.find(qn("w:tcBorders"))
                if b is not None:
                    for el in b:
                        el.set(qn("w:val"), "nil")
            else:
                cell_shade(cell, "E9F1F8" if "hl" in classes else "F7FAFD")
                cell_borders(cell)
                tc_pr = cell._tc.get_or_add_tcPr()
                b = tc_pr.find(qn("w:tcBorders"))
                if b is not None:
                    for el in b:
                        el.set(qn("w:val"), "single")
                        el.set(qn("w:sz"), "4")
                        el.set(qn("w:color"), "B9CFE6")
                cell_margins(table, top=70, left=40, bottom=70, right=40)
                d.find(string=True, recursive=False)
                parts = [t.strip() for t in d.get_text(separator="|").split("|") if t.strip()]
                if parts:
                    r = p.add_run(parts[0])
                    set_run_font(r, CN_HEAD, LATIN_HEAD, 8.6, bold=True, color=C_DARK)
                    if len(parts) > 1:
                        p2 = cell.add_paragraph()
                        p2.paragraph_format.space_before = Pt(0)
                        p2.paragraph_format.space_after = Pt(0)
                        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        r2 = p2.add_run(parts[1])
                        set_run_font(r2, CN_HEAD, LATIN_HEAD, 7.6, color=C_GRAY)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(0)
        sp.paragraph_format.line_spacing = 0.5


# ---------------------------------------------------------------- 封面
def build_cover(doc, cover):
    h1 = cover.find("h1")
    h2 = cover.find("h2")
    tag = cover.select_one(".tag")
    meta = cover.select_one("table.meta")
    foot = cover.select_one(".foot")

    spacer(doc, 4, 14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    if tag:
        r = p.add_run(text_of(tag).replace(" ", ""))
        set_run_font(r, CN_HEAD, LATIN_HEAD, 10.5, color=C_BLUE)
    para_bottom_border(p, color="2B6CB0", sz=8)

    spacer(doc, 6, 16)

    if h1:
        lines = [t.strip() for t in h1.get_text(separator="\n").split("\n") if t.strip()]
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = Pt(40)
        for i, line in enumerate(lines):
            if i:
                p.add_run().add_break()
            r = p.add_run(line)
            set_run_font(r, CN_HEAD, LATIN_HEAD, 28, bold=True, color=C_DARK)

    spacer(doc, 2, 12)

    if h2:
        lines = [t.strip() for t in h2.get_text(separator="\n").split("\n") if t.strip()]
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(26)
        for i, line in enumerate(lines):
            if i:
                p.add_run().add_break()
            r = p.add_run(line)
            set_run_font(r, CN_HEAD, LATIN_HEAD, 11.5, color=RGBColor(0x4A, 0x5F, 0x73))

    spacer(doc, 7, 18)

    if meta:
        table = doc.add_table(rows=0, cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        fixed_layout(table)
        table.columns[0].width = Cm(3.4)
        table.columns[1].width = Cm(7.4)
        for tr in meta.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 2:
                continue
            row = table.add_row()
            for i in range(2):
                cell = row.cells[i]
                cell.width = Cm(3.4 if i == 0 else 7.4)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.space_before = Pt(3)
                cell_borders(cell, others="nil")
                tc_pr = cell._tc.get_or_add_tcPr()
                b = tc_pr.find(qn("w:tcBorders"))
                if b is not None:
                    for el in b:
                        if el.tag == qn("w:bottom"):
                            el.set(qn("w:val"), "single")
                            el.set(qn("w:sz"), "4")
                            el.set(qn("w:color"), "E3E9EF")
                r = p.add_run(text_of(tds[i]))
                set_run_font(
                    r,
                    CN_HEAD if i == 0 else CN_BODY,
                    LATIN_HEAD if i == 0 else LATIN_BODY,
                    10,
                    color=C_GRAY if i == 0 else C_DARK,
                )

    spacer(doc, 3, 14)

    if foot:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(8)
        para_top_border(p, color="12324F", sz=10)
        r = p.add_run(text_of(foot))
        set_run_font(r, CN_BODY, LATIN_BODY, 8.5, color=C_GRAY)


# ---------------------------------------------------------------- 主流程
def build():
    soup = BeautifulSoup(open(SRC, encoding="utf-8").read(), "lxml")
    doc = Document()

    # 页面设置
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.1)
    sec.different_first_page_header_footer = True

    # 样式
    normal = doc.styles["Normal"]
    set_style_font(normal, CN_BODY, LATIN_BODY, 10.5, color=C_TEXT)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(4)

    h1s = doc.styles["Heading 1"]
    set_style_font(h1s, CN_HEAD, LATIN_HEAD, 17, bold=True, color=C_DARK)
    h1s.paragraph_format.page_break_before = True
    h1s.paragraph_format.space_before = Pt(0)
    h1s.paragraph_format.space_after = Pt(12)
    h1s.paragraph_format.keep_with_next = True

    h2s = doc.styles["Heading 2"]
    set_style_font(h2s, CN_HEAD, LATIN_HEAD, 12, bold=True, color=RGBColor(0x1A, 0x4A, 0x7A))
    h2s.paragraph_format.space_before = Pt(12)
    h2s.paragraph_format.space_after = Pt(6)
    h2s.paragraph_format.keep_with_next = True

    h3s = doc.styles["Heading 3"]
    set_style_font(h3s, CN_HEAD, LATIN_HEAD, 10.5, bold=True, color=RGBColor(0x26, 0x40, 0x5A))
    h3s.paragraph_format.space_before = Pt(10)
    h3s.paragraph_format.space_after = Pt(4)
    h3s.paragraph_format.keep_with_next = True

    # 页眉页脚
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run("工厂安全帽与离岗检测专项方案　|　架构稿 V0.1")
    set_run_font(hr, CN_HEAD, LATIN_HEAD, 8.5, color=C_GRAY)
    para_bottom_border(hdr, color="C7D8E8", sz=4)

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = ftr.add_run("第 ")
    set_run_font(r, CN_BODY, LATIN_BODY, 9, color=C_GRAY)
    add_field(ftr, "PAGE")
    r = ftr.add_run(" 页 / 共 ")
    set_run_font(r, CN_BODY, LATIN_BODY, 9, color=C_GRAY)
    add_field(ftr, "NUMPAGES")
    r = ftr.add_run(" 页")
    set_run_font(r, CN_BODY, LATIN_BODY, 9, color=C_GRAY)

    # 封面
    cover = soup.select_one("section.cover")
    build_cover(doc, cover)

    # 目录
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("目　　录")
    set_run_font(r, CN_HEAD, LATIN_HEAD, 18, bold=True, color=C_DARK)
    para_bottom_border(p, color="12324F", sz=12)

    toc_par = doc.add_paragraph()
    add_field(
        toc_par,
        'TOC \\o "1-2" \\h \\z \\u',
        placeholder="目录将在打开文档后自动生成，如未显示请按 F9 更新。",
        size=10.5,
    )

    # 正文
    for section in soup.select("section.chapter"):
        for node in section.children:
            if not isinstance(node, Tag):
                continue
            cls = node.get("class") or []
            name = node.name.lower()

            if name == "h2" and "sec" in cls:
                num_el = node.select_one(".num")
                num = text_of(num_el) if num_el else ""
                title = text_of(node)
                if num_el:
                    title = title[len(num) :].strip()
                heading = doc.add_heading(level=1)
                heading.paragraph_format.space_before = Pt(0)
                heading.paragraph_format.space_after = Pt(4)
                heading.paragraph_format.line_spacing = 1.0
                if num:
                    r = heading.add_run(num + "  ")
                    set_run_font(r, CN_HEAD, LATIN_HEAD, 17, bold=True, color=C_BLUE)
                r = heading.add_run(title)
                set_run_font(r, CN_HEAD, LATIN_HEAD, 17, bold=True, color=C_DARK)
                para_bottom_border(heading, color="12324F", sz=12)

            elif name == "h3":
                heading = doc.add_heading(level=2)
                r = heading.add_run(text_of(node))
                set_run_font(r, CN_HEAD, LATIN_HEAD, 12, bold=True, color=RGBColor(0x1A, 0x4A, 0x7A))

            elif name == "h4":
                heading = doc.add_heading(level=3)
                r = heading.add_run(text_of(node))
                set_run_font(r, CN_HEAD, LATIN_HEAD, 10.5, bold=True, color=RGBColor(0x26, 0x40, 0x5A))

            elif name == "p":
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.first_line_indent = Pt(21)
                add_inline(p, node)

            elif name in ("ul", "ol"):
                items = node.find_all("li", recursive=False)
                for i, li in enumerate(items):
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.left_indent = Cm(0.85)
                    p.paragraph_format.first_line_indent = Cm(-0.45)
                    p.paragraph_format.space_after = Pt(3)
                    prefix = "•  " if name == "ul" else f"{i + 1}.  "
                    r = p.add_run(prefix)
                    set_run_font(r, CN_BODY, LATIN_BODY, 10.5, color=C_TEXT)
                    add_inline(p, li)

            elif name == "table":
                add_table(doc, node)

            elif name == "pre":
                add_code(doc, node.get_text().strip("\n"))

            elif name == "div":
                if "box" in cls or "lead" in cls:
                    lab = node.select_one(".lab")
                    label = text_of(lab) if lab else ""
                    " ".join(cls)
                    if "warn" in cls:
                        fill, bar = "FDF7EF", "C9821F"
                    elif "lead" in cls:
                        fill, bar = "F4F8FC", "12324F"
                    else:
                        fill, bar = "F4F8FC", "2B6CB0"
                    body_node = node
                    add_box(doc, label, body_node, fill=fill, bar=bar)
                elif "arch" in cls:
                    add_arch(doc, node)

        # 清掉章节末尾的空段落，避免其被挤到下一页产生空白页
        while True:
            kids = [c for c in doc.element.body.iterchildren() if c.tag != qn("w:sectPr")]
            if not kids:
                break
            last = kids[-1]
            if last.tag == qn("w:p") and not "".join(last.itertext()).strip():
                doc.element.body.remove(last)
            else:
                break

    doc.core_properties.title = "工厂安全帽与离岗检测专项方案（架构稿）"
    doc.core_properties.subject = "50 亩厂区 · 60 路 · 100 万预算 · 章节骨架与待确定项"
    doc.core_properties.author = "技术方案组"
    doc.save(OUT_DOCX)
    print("saved:", OUT_DOCX, os.path.getsize(OUT_DOCX))


if __name__ == "__main__":
    build()
