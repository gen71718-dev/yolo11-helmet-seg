import os
import re

import win32com.client

BASE = r"D:\download\YOLO11\ultralytics-8.3.163\ultralytics-8.3.163\security_proposal"
DOCX = os.path.join(BASE, "工厂安全帽与离岗检测系统方案_简版_V1.0.docx")
PDF = os.path.join(BASE, "工厂安全帽与离岗检测系统方案_简版_V1.0.pdf")


def update_toc(doc):
    doc.Fields.Update()
    for i in range(1, doc.TablesOfContents.Count + 1):
        doc.TablesOfContents(i).Update()


def compact_toc_styles(doc):
    hit = 0
    for i in range(1, doc.Styles.Count + 1):
        st = doc.Styles.Item(i)
        try:
            name = st.NameLocal or ""
        except Exception:
            continue
        if re.fullmatch(r"(TOC|目录)\s*[1-9](\s*CharProp\d*)?", name):
            pf = st.ParagraphFormat
            pf.LineSpacingRule = 0  # 单倍行距
            pf.SpaceBefore = 0
            pf.SpaceAfter = 0
            st.Font.Size = 9
            hit += 1
    return hit


app = win32com.client.Dispatch("KWPS.Application")
app.Visible = False
app.DisplayAlerts = 0

doc = app.Documents.Open(DOCX)
print("toc styles:", compact_toc_styles(doc))
for _ in range(2):
    update_toc(doc)

doc.Save()
TMP = os.path.join(BASE, "_export_tmp.pdf")
doc.ExportAsFixedFormat(TMP, 17)
pages = doc.ComputeStatistics(2)
doc.Close(0)
app.Quit()

try:
    os.replace(TMP, PDF)
except OSError:
    print("PDF 被占用，新文件已导出为", TMP)
    raise SystemExit(0)

print("pages:", pages)
print("docx:", os.path.getsize(DOCX))
print("pdf:", os.path.getsize(PDF))
