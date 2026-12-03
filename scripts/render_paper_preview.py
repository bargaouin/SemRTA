"""Readable PDF from the actual LaTeX draft when a TeX distribution is absent.

This is a source-derived preview, not conference typesetting. Requires the
optional `paper` extra (ReportLab, Pillow). Math is rendered by Matplotlib.
"""
from __future__ import annotations
import hashlib
import html
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from semrta.io import save_json,digest

root=Path(__file__).resolve().parents[1]
paper=root/"paper"
source=(paper/"main.tex").read_text()
macrotext=(paper/"generated/numbers.tex").read_text()
macros=dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",macrotext))
body=source.split(r"\maketitle",1)[1].split(r"\bibliographystyle",1)[0]
for name,value in macros.items():
    body=re.sub(r"\\"+name+r"\b(?:\{\})?",lambda _:value,body)
cites=[]
for keys in re.findall(r"\\cite\{([^}]+)\}",body):
    for key in keys.split(","):
        if key not in cites:
            cites.append(key)
refnums={key:i+1 for i,key in enumerate(cites)}
references={
"sha2001":"L. Sha. Using Simplicity to Control Complexity. IEEE Software 18(4):20-28, 2001. DOI: 10.1109/MS.2001.936213.",
"ames2017":"A. D. Ames, X. Xu, J. W. Grizzle, P. Tabuada. Control Barrier Function Based Quadratic Programs for Safety Critical Systems. IEEE TAC 62(8):3861-3876, 2017. DOI: 10.1109/TAC.2016.2638961.",
"feng2025":"Z. Feng, H. Zhang, S. Bansal. From Words to Safety: Language-Conditioned Safety Filtering for Robot Navigation. arXiv:2511.05889, 2025.",
"ravichandran2026":"Z. Ravichandran, A. Robey, V. Kumar, G. J. Pappas, H. Hassani. Safety Guardrails for LLM-Enabled Robots. arXiv:2503.07885v2, 2026.",
"ren2023":"A. Z. Ren et al. Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners. arXiv:2307.01928, 2023.",
"lidard2024":"J. Lidard, H. Pham, A. Bachman, B. Boateng, A. Majumdar. Risk-Calibrated Human-Robot Interaction via Set-Valued Intent Prediction. RSS, 2024. DOI: 10.15607/RSS.2024.XX.027.",
"sundarsingh2026":"D. Smith Sundarsingh, J. Wang, J. V. Deshmukh, Y. Kantaros. ConformalNL2LTL: Translating Natural Language Instructions into Temporal Logic Formulas with Conformal Correctness Guarantees. arXiv:2504.21022v2, 2026.",
"angelopoulos2022":"A. N. Angelopoulos, S. Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511v6, 2022.",
}
assetdir=paper/"preview_assets"
assetdir.mkdir(exist_ok=True)

def math_image(formula):
    formula=re.sub(r"\s+", " ", formula.strip()).replace(r"\text{",r"\mathrm{")
    formula=formula.replace(r"\text{ in group }",r"\mathrm{\ in\ group\ }")
    name=hashlib.sha256(formula.encode()).hexdigest()[:16]+".png"
    path=assetdir/name
    if not path.exists():
        math_to_image("$"+formula+"$",str(path),prop=FontProperties(size=10),dpi=210,color="#142b40")
    with PILImage.open(path) as im:
        width,height=im.size
    return path,width*72/210,height*72/210

def paragraph(text):
    text=re.sub(r"\\cite\{([^}]+)\}",lambda m:"["+", ".join(str(refnums[k]) for k in m.group(1).split(","))+"]",text)
    text=re.sub(r"\\ref\{([^}]+)\}",lambda m:{"fig:trajectory":"1","fig:ablation":"2","tab:all":"1"}.get(m.group(1),m.group(1)),text)
    text=re.sub(r"\\label\{[^}]+\}","",text)
    text=text.replace(r"\%","%").replace("~"," ").replace("``",'"').replace("''",'"').replace("--","-")
    text=re.sub(r"\s+"," ",text).strip()
    bits=re.split(r"(\$[^$]+\$)",text)
    result=[]
    for bit in bits:
        if bit.startswith("$") and bit.endswith("$"):
            path,w,h=math_image(bit[1:-1])
            result.append(f'<img src="{path}" width="{w:.2f}" height="{h:.2f}" valign="middle"/>')
        else:
            result.append(html.escape(bit.replace("{}","")))
    return "".join(result)

equations=[]
def eq_replace(match):
    equations.append(match.group(1))
    return f"\n\n[[EQUATION:{len(equations)-1}]]\n\n"
body=re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}",eq_replace,body,flags=re.S)
figures=[]
def fig_replace(match):
    block=match.group(0)
    image=re.search(r"\\includegraphics\[[^]]*\]\{([^}]+)\}",block).group(1)
    caption=re.search(r"\\caption\{(.*?)\}\s*\\label",block,re.S).group(1)
    figures.append((image,caption))
    return f"\n\n[[FIGURE:{len(figures)-1}]]\n\n"
body=re.sub(r"\\begin\{figure\}.*?\\end\{figure\}",fig_replace,body,flags=re.S)
tables=[]
def table_replace(match):
    caption=re.search(r"\\caption\{(.*?)\}\s*\\label",match.group(0),re.S).group(1)
    tables.append(caption)
    return "\n\n[[TABLE:0]]\n\n"
body=re.sub(r"\\begin\{table\}.*?\\end\{table\}",table_replace,body,flags=re.S)
body=body.replace(r"\begin{abstract}","\n\n[[HEADING:Abstract]]\n\n").replace(r"\end{abstract}","\n\n")
section=0
subsection=0
def heading_replace(m):
    global section,subsection
    if m.group(1)=="section":
        section+=1
        subsection=0
        return f"\n\n[[HEADING:{section}. {m.group(2)}]]\n\n"
    subsection+=1
    return f"\n\n[[SUBHEADING:{section}.{subsection} {m.group(2)}]]\n\n"
body=re.sub(r"\\(subsection|section)\{([^}]+)\}",heading_replace,body)

styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="PaperTitle",fontName="Helvetica-Bold",fontSize=19,leading=23,textColor=colors.HexColor("#15344b"),spaceAfter=12))
styles.add(ParagraphStyle(name="PaperBody",fontName="Helvetica",fontSize=9.3,leading=13.5,spaceAfter=7))
styles.add(ParagraphStyle(name="PaperHeading",fontName="Helvetica-Bold",fontSize=12,leading=15,spaceBefore=12,spaceAfter=6,textColor=colors.HexColor("#15344b"),keepWithNext=True))
styles.add(ParagraphStyle(name="PaperSubheading",fontName="Helvetica-Bold",fontSize=10,leading=13,spaceBefore=7,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name="PaperCaption",fontName="Helvetica",fontSize=8.2,leading=11,spaceAfter=10))
story=[Paragraph("SemRTA: Evaluating Runtime Assurance under Semantic Uncertainty in Spoken Robot Commands",styles["PaperTitle"]),
       Paragraph("Anonymous research draft | November 29, 2026",styles["PaperBody"]),
       Paragraph("Controlled simulation study. Measured speech experiments remain to be run on Athena.",styles["PaperCaption"])]
markdown=["# SemRTA: Evaluating Runtime Assurance under Semantic Uncertainty in Spoken Robot Commands","","Anonymous research draft - November 29, 2026",""]
figure_number=0
for block in re.split(r"\n\s*\n",body):
    block=block.strip()
    if not block:
        continue
    if block.startswith("[[HEADING:") or block.startswith("[[SUBHEADING:"):
        sub=block.startswith("[[SUBHEADING:")
        title=block.split(":",1)[1][:-2]
        story.append(Paragraph(html.escape(title),styles["PaperSubheading" if sub else "PaperHeading"]))
        markdown.extend([("### " if sub else "## ")+title,""])
    elif block.startswith("[[EQUATION:"):
        formula=equations[int(block.split(":")[1][:-2])]
        path,w,h=math_image(formula)
        ratio=min(1.,460/w)
        story.extend([Spacer(1,3),Image(str(path),width=w*ratio,height=h*ratio),Spacer(1,9)])
        markdown.extend(["$$",formula.strip(),"$$",""])
    elif block.startswith("[[FIGURE:"):
        image,caption=figures[int(block.split(":")[1][:-2])]
        png=root/"results/controlled_local"/("illustrations/trajectory.png" if "trajectory" in image else "ablation.png")
        with PILImage.open(png) as im:
            w,h=im.size
        width=450 if "ablation" in image else 410
        figure_number+=1
        story.append(KeepTogether([Image(str(png),width=width,height=width*h/w),
            Paragraph(f"Figure {figure_number}. "+paragraph(caption),styles["PaperCaption"])]))
        markdown.extend([f"![Figure {figure_number}]({image})",re.sub(r"\s+"," ",caption),""])
    elif block.startswith("[[TABLE:"):
        import csv
        rr=list(csv.DictReader((root/"results/controlled_local/summary.csv").open()))
        values=[["Method","Failure (%)","Safe completion (%)","Ask (%)"]]
        values += [[r["method"],f"{100*float(r['unsafe']):.1f}",f"{100*float(r['safe_completion']):.1f}",f"{100*float(r['asked']):.1f}"] for r in rr]
        table=Table(values,colWidths=[190,88,120,75],repeatRows=1,hAlign="LEFT")
        table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
            ("FONTSIZE",(0,0),(-1,-1),8.3),("BOTTOMPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),5),
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6eef3")),("BACKGROUND",(0,1),(-1,1),colors.HexColor("#e5f3ef")),
            ("ALIGN",(1,0),(-1,-1),"RIGHT"),("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#68879b")),
            ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#68879b"))]))
        story.append(KeepTogether([table,Spacer(1,5),Paragraph("Table 1. "+paragraph(tables[0]),styles["PaperCaption"])]))
        markdown.extend([(root/"results/controlled_local/RESULTS.md").read_text(),""])
    else:
        story.append(Paragraph(paragraph(block),styles["PaperBody"]))
        md=re.sub(r"\\cite\{([^}]+)\}",lambda m:"["+", ".join(str(refnums[k]) for k in m.group(1).split(","))+"]",block)
        markdown.extend([re.sub(r"\s+"," ",md).replace(r"\%","%").replace("~"," "),""])
story.append(Paragraph("References",styles["PaperHeading"]))
markdown.extend(["## References",""])
for key in cites:
    text=f"[{refnums[key]}] {references[key]}"
    story.append(Paragraph(html.escape(text),styles["PaperCaption"]))
    markdown.append(text+"\n")
def page_footer(canvas,doc):
    canvas.saveState()
    canvas.setFont("Helvetica",7)
    canvas.setFillColor(colors.HexColor("#647887"))
    canvas.drawString(48,28,"SemRTA | source-derived research preview | controlled simulation")
    canvas.drawRightString(564,28,str(doc.page))
    canvas.restoreState()
doc=SimpleDocTemplate(str(paper/"main.pdf"),pagesize=(612,792),leftMargin=48,rightMargin=48,topMargin=44,bottomMargin=44,
    title="SemRTA: controlled simulation research draft",author="Anonymous research draft")
doc.build(story,onFirstPage=page_footer,onLaterPages=page_footer)
(paper/"manuscript.md").write_text("\n".join(markdown)+"\n")
save_json(paper/"preview_provenance.json",{"renderer":"ReportLab source-derived readable preview; LaTeX toolchain unavailable",
    "source_sha256":digest(paper/"main.tex"),"numbers_sha256":digest(paper/"generated/numbers.tex"),
    "output_sha256":digest(paper/"main.pdf")})
print(paper/"main.pdf")
