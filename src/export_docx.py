"""Export paper/main.tex + paper/main.bbl + paper/figures/*.png to a clean Word (.docx).

Uses python-docx to produce a formatted Chinese academic paper matching main.pdf:
- Cover page with course title, paper title, and student metadata
- Abstract and Keywords
- All numbered sections, subsections, paragraphs, equations, tables, and 7 figures
- Exact GB/T 7714 numbered bibliography [1]..[27] parsed from main.bbl
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


def set_run_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12, bold: bool = False):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), cn_font)


def parse_bbl(bbl_path: Path) -> Tuple[Dict[str, int], List[str]]:
    """Parse main.bbl into {cite_key: 1-based index} and formatted GB/T 7714 strings."""
    text = bbl_path.read_text(encoding="utf-8")
    entries = re.split(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", text)
    key_to_num: Dict[str, int] = {}
    formatted: List[str] = []
    idx = 0
    for i in range(1, len(entries), 2):
        idx += 1
        key = entries[i].strip()
        raw = entries[i + 1]
        raw = raw.split(r"\end{thebibliography}")[0]
        raw = re.sub(r"\\newblock\s*", " ", raw)
        raw = re.sub(r"\\emph\{([^}]+)\}", r"\1", raw)
        raw = re.sub(r"\\url\{([^}]+)\}", r"\1", raw)
        raw = re.sub(r"\\doi\{([^}]+)\}", r"DOI: \1", raw)
        raw = re.sub(r"\{\\'([a-zA-Z])\}", r"\1", raw)
        raw = re.sub(r"\{\\l\}", "l", raw)
        raw = raw.replace(r"\&", "&").replace("--", "-").replace("~", " ")
        raw = re.sub(r"[{}]", "", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        key_to_num[key] = idx
        formatted.append(f"[{idx}] {raw}")
    return key_to_num, formatted


def clean_latex_inline(
    text: str,
    key_to_num: Dict[str, int],
    label_map: Dict[str, str],
) -> str:
    """Convert inline LaTeX markup to clean readable Unicode text for Word."""
    # Citations: \cite{a,b} -> [1, 2]
    def repl_cite(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        nums = sorted(key_to_num.get(k, 0) for k in keys)
        return "[" + ", ".join(str(n) for n in nums) + "]"

    text = re.sub(r"\\cite\{([^}]+)\}", repl_cite, text)
    text = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({label_map.get(m.group(1), '?')})", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), text)

    # Common math & text replacements
    repls = [
        (r"\textasciitilde", "~"),
        (r"\%", "%"),
        (r"\&", "&"),
        (r"\,", " "),
        (r"\ ", " "),
        (r"\!", ""),
        (r"\qquad", "  "),
        (r"\quad", " "),
        (r"\times", "×"),
        (r"\approx", "≈"),
        (r"\equiv", "≡"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\in", "∈"),
        (r"\subset", "⊂"),
        (r"\cup", "∪"),
        (r"\to", "→"),
        (r"\dots", "…"),
        (r"\cdots", "···"),
        (r"\cdot", "·"),
        (r"\alpha", "α"),
        (r"\omega", "ω"),
        (r"\pi", "π"),
        (r"\rho", "ρ"),
        (r"\lambda", "λ"),
        (r"\mu", "μ"),
        (r"\sigma", "σ"),
        (r"\tau", "τ"),
        (r"\phi", "φ"),
        (r"\theta", "θ"),
        (r"\xi", "ξ"),
        (r"\Delta", "Δ"),
        (r"\Omega", "Ω"),
        (r"\mathrm{e}", "e"),
        (r"\mathrm{i}", "i"),
        (r"\mathrm{d}", "d"),
        (r"\mathrm{Tr}", "Tr"),
        (r"\mathrm{Im}", "Im"),
        (r"\mathrm{Re}", "Re"),
        (r"\mathrm{T}", "T"),
        (r"\mathrm{H}", "H"),
        (r"\operatorname{arccosh}", "arccosh"),
        (r"\operatorname{Canon}", "Canon"),
        (r"\mathbb{R}", "R"),
        (r"\mathcal{C}", "C"),
        (r"\mathcal{R}", "R"),
        (r"\mathcal{E}", "E"),
        (r"\mathcal{L}", "L"),
        (r"\det", "det"),
        (r"\cos", "cos"),
        (r"\sin", "sin"),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\log_{10}", "log10"),
        (r"~", " "),
        (r"---", "—"),
        (r"--", "–"),
        (r"\'", "'"),
    ]
    for old, new in repls:
        text = text.replace(old, new)

    # Unwrap simple commands iteratively
    for _ in range(4):
        text = re.sub(r"\\(?:textbf|texttt|mathrm|mathbf|bm|hat|tilde|bar)\{([^{}]+)\}", r"\1", text)
        text = re.sub(r"\\(?:dfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
        text = re.sub(r"\\(?:big|Big|left|right)\s*", "", text)
    text = text.replace("$", "")
    text = re.sub(r"\{,\}", ",", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_label_map(tex: str) -> Dict[str, str]:
    """Assign exact section, equation, figure, and table numbers matching LaTeX."""
    lmap: Dict[str, str] = {}
    sec_i = sub_i = eq_i = fig_i = tab_i = 0

    token_re = re.compile(
        r"(\\section\{[^}]+\}|\\subsection\{[^}]+\}|\\begin\{equation\}|\\begin\{figure\}|\\begin\{table\}|\\label\{[^}]+\})"
    )
    current = ""
    for m in token_re.finditer(tex):
        tok = m.group(1)
        if tok.startswith(r"\section{"):
            sec_i += 1
            sub_i = 0
            current = str(sec_i)
        elif tok.startswith(r"\subsection{"):
            sub_i += 1
            current = f"{sec_i}.{sub_i}"
        elif tok == r"\begin{equation}":
            eq_i += 1
            current = str(eq_i)
        elif tok == r"\begin{figure}":
            fig_i += 1
            current = str(fig_i)
        elif tok == r"\begin{table}":
            tab_i += 1
            current = str(tab_i)
        elif tok.startswith(r"\label{"):
            key = tok[7:-1]
            lmap[key] = current
    return lmap


def add_body_paragraph(doc: Document, text: str, first_line_indent: bool = True, bold_prefix: str | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    if first_line_indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=12, bold=True)
    r = p.add_run(text)
    set_run_font(r, size_pt=12, bold=False)
    return p


def add_styled_table(doc: Document, caption: str, headers: List[str], rows: List[List[str]]):
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(4)
    r = cap_p.add_run(caption)
    set_run_font(r, cn_font="黑体", size_pt=10.5, bold=True)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        set_run_font(run, cn_font="黑体", size_pt=9.5, bold=True)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(val)
            set_run_font(run, cn_font="宋体", size_pt=9.5, bold=False)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure_block(doc: Document, img_path: Path, caption: str, width_cm: float = 14.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, cn_font="宋体", size_pt=10.5, bold=True)


def export_docx(paper_dir: Path) -> Path:
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    key_to_num, refs = parse_bbl(paper_dir / "main.bbl")
    label_map = build_label_map(tex)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(3.18)
        section.right_margin = Cm(3.18)

    # ---- Cover Page ----
    p_school = doc.add_paragraph()
    p_school.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_school.paragraph_format.space_before = Pt(36)
    r = p_school.add_run("南京航空航天大学")
    set_run_font(r, cn_font="黑体", size_pt=24, bold=True)

    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_before = Pt(18)
    r = p_course.add_run("《弹性波漫谈》课程论文")
    set_run_font(r, cn_font="黑体", size_pt=22, bold=True)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(28)
    p_title.paragraph_format.space_after = Pt(36)
    r = p_title.add_run("基于传递矩阵法与深度学习的一维多层声子晶体\n弹性波带隙正演计算与逆向设计")
    set_run_font(r, cn_font="黑体", size_pt=16, bold=True)

    for k, v in [
        ("学院", "人工智能学院"),
        ("专业", "人工智能"),
        ("班级", "2426001"),
        ("学号", "242600101"),
        ("姓名", "张石彬"),
        ("日期", "2026年12月"),
    ]:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.space_after = Pt(10)
        rk = pm.add_run(f"{k}：")
        set_run_font(rk, cn_font="楷体", size_pt=14, bold=True)
        rv = pm.add_run(v)
        set_run_font(rv, cn_font="楷体", size_pt=14, bold=False)

    doc.add_page_break()

    # ---- Abstract ----
    p_ah = doc.add_paragraph()
    p_ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ah.paragraph_format.space_after = Pt(10)
    r = p_ah.add_run("摘  要")
    set_run_font(r, cn_font="黑体", size_pt=15, bold=True)

    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\vspace", tex, re.S)
    abs_text = clean_latex_inline(abs_m.group(1), key_to_num, label_map)
    add_body_paragraph(doc, abs_text, first_line_indent=True)

    kw_m = re.search(r"\\textbf\{关键词：\}(.*?)\\end\{abstract\}", tex, re.S)
    kw_text = clean_latex_inline(kw_m.group(1), key_to_num, label_map)
    add_body_paragraph(doc, kw_text, first_line_indent=False, bold_prefix="关键词：")

    doc.add_page_break()

    # ---- Body Parsing ----
    body = tex.split(r"\section{引言}", 1)[1].split(r"\reference", 1)[0]
    body = r"\section{引言}" + body

    # Split body into structural blocks
    block_re = re.compile(
        r"(\\section\{[^}]+\}|\\subsection\{[^}]+\}|\\begin\{equation\}.*?\\end\{equation\}|"
        r"\\begin\{figure\}.*?\\end\{figure\}|\\begin\{table\}.*?\\end\{table\}|"
        r"\\begin\{itemize\}.*?\\end\{itemize\}|\\begin\{enumerate\}.*?\\end\{enumerate\})",
        re.S,
    )

    sec_i = sub_i = eq_i = fig_i = tab_i = 0
    pos = 0
    for m in block_re.finditer(body):
        # Process plain text before this block
        pre = body[pos : m.start()].strip()
        for para in re.split(r"\n\s*\n", pre):
            para = re.sub(r"%.*", "", para).strip()
            para = re.sub(r"\\label\{[^}]+\}", "", para).strip()
            if para:
                cleaned = clean_latex_inline(para, key_to_num, label_map)
                if cleaned:
                    add_body_paragraph(doc, cleaned)

        blk = m.group(1)
        if blk.startswith(r"\section{"):
            sec_i += 1
            sub_i = 0
            title = blk[9:-1]
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(f"{sec_i}  {title}")
            set_run_font(r, cn_font="黑体", size_pt=14, bold=True)
        elif blk.startswith(r"\subsection{"):
            sub_i += 1
            title = blk[12:-1]
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(f"{sec_i}.{sub_i}  {title}")
            set_run_font(r, cn_font="黑体", size_pt=12.5, bold=True)
        elif blk.startswith(r"\begin{equation}"):
            eq_i += 1
            inner = re.sub(r"\\begin\{equation\}|\\end\{equation\}|\\label\{[^}]+\}", "", blk).strip()
            inner = inner.replace(r"\begin{pmatrix}", "[").replace(r"\end{pmatrix}", "]").replace(r"\\", "; ")
            eq_str = clean_latex_inline(inner, key_to_num, label_map)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(f"{eq_str}        ({eq_i})")
            set_run_font(r, cn_font="宋体", en_font="Cambria Math", size_pt=11)
        elif blk.startswith(r"\begin{figure}"):
            fig_i += 1
            img_m = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", blk)
            cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", blk, re.S)
            if img_m and cap_m:
                img_rel = img_m.group(1).replace(".pdf", ".png")
                img_path = paper_dir / img_rel
                cap = f"图 {fig_i}  " + clean_latex_inline(cap_m.group(1), key_to_num, label_map)
                if img_path.exists():
                    add_figure_block(doc, img_path, cap)
        elif blk.startswith(r"\begin{table}"):
            tab_i += 1
            cap_m = re.search(r"\\caption\{(.*?)\}\s*\\label", blk, re.S)
            cap = f"表 {tab_i}  " + clean_latex_inline(cap_m.group(1), key_to_num, label_map)
            tab_m = re.search(r"\\toprule(.*?)\\midrule(.*?)\\bottomrule", blk, re.S)
            if tab_m:
                h_raw = tab_m.group(1).strip().rstrip("\\").strip()
                headers = [clean_latex_inline(c, key_to_num, label_map) for c in h_raw.split("&")]
                rows = []
                for line in tab_m.group(2).strip().split(r"\\"):
                    line = line.strip()
                    if not line:
                        continue
                    cols = [clean_latex_inline(c, key_to_num, label_map) for c in line.split("&")]
                    if len(cols) == len(headers):
                        rows.append(cols)
                add_styled_table(doc, cap, headers, rows)
        elif blk.startswith(r"\begin{itemize}") or blk.startswith(r"\begin{enumerate}"):
            is_enum = blk.startswith(r"\begin{enumerate}")
            items = re.split(r"\\item\s+", blk)[1:]
            for idx_it, it in enumerate(items, 1):
                it = re.sub(r"\\end\{(?:itemize|enumerate)\}", "", it).strip()
                prefix = f"({idx_it}) " if is_enum else "• "
                cleaned = clean_latex_inline(it, key_to_num, label_map)
                add_body_paragraph(doc, cleaned, first_line_indent=True, bold_prefix=prefix)

        pos = m.end()

    # Trailing text after last block
    tail = body[pos:].strip()
    for para in re.split(r"\n\s*\n", tail):
        para = re.sub(r"%.*", "", para).strip()
        para = re.sub(r"\\newpage", "", para).strip()
        if para:
            cleaned = clean_latex_inline(para, key_to_num, label_map)
            if cleaned:
                add_body_paragraph(doc, cleaned)

    # ---- References ----
    doc.add_page_break()
    p_rh = doc.add_paragraph()
    p_rh.paragraph_format.space_after = Pt(8)
    r = p_rh.add_run("参考文献")
    set_run_font(r, cn_font="黑体", size_pt=14, bold=True)

    for ref in refs:
        pr = doc.add_paragraph()
        pr.paragraph_format.line_spacing = 1.25
        pr.paragraph_format.space_after = Pt(3)
        pr.paragraph_format.left_indent = Cm(0.75)
        pr.paragraph_format.first_line_indent = Cm(-0.75)
        rr = pr.add_run(ref)
        set_run_font(rr, cn_font="宋体", size_pt=10.5, bold=False)

    out_path = paper_dir / "main.docx"
    doc.save(str(out_path))
    print(f"Exported Word document: {out_path} ({len(refs)} references, {fig_i} figures, {tab_i} tables)")
    return out_path


if __name__ == "__main__":
    export_docx(Path("paper"))
