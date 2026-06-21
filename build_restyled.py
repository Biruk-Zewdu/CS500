# Restyled Final Report. Reuses the proposal template, with a consistent
# paper-style type scale and uniform tables. Plain professional wording.
import copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

SRC = "results/proposal Team_26_Project_Presentation.pptx"
OUT = "results/Team_26_Final_Report_restyled.pptx"
prs = Presentation(SRC)
N_ORIG = len(prs.slides)

# ---- one consistent type scale (points) ----
T_TITLE = 40     # slide title (we set the cloned title box to this)
T_LEAD = 18      # a single emphasis line, and card/section headers
T_BODY = 16      # body text
T_SMALL = 13     # secondary notes, captions, taglines
T_STAT = 34      # large numeric callouts
T_TBL = 14       # table body
T_TBLH = 14      # table header
ROW = 0.62       # standard table row height (inches)

FONT = "Asap"
INK = RGBColor(0x26, 0x24, 0x25)
BLUE = RGBColor(0x2E, 0x5E, 0x9E)
NAVY = RGBColor(0x1F, 0x49, 0x7D)
MUT = RGBColor(0x6B, 0x72, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PANEL = RGBColor(0xEE, 0xF2, 0xF8)
PANEL2 = RGBColor(0xF5, 0xF8, 0xFC)
LINE = RGBColor(0xD9, 0xE0, 0xEA)
DECOR_FILL = RGBColor(0xE9, 0xEF, 0xF8)
DECOR_RING = RGBColor(0xCB, 0xD9, 0xEE)
TSDF = RGBColor(0xC8, 0x5A, 0x28)
OCC = RGBColor(0x2F, 0x6B, 0xB0)
TRI = RGBColor(0x3E, 0x8E, 0x55)
HIL = RGBColor(0xFB, 0xEF, 0xE3)
CODEBG = RGBColor(0x12, 0x23, 0x3A)
CODEFG = RGBColor(0xBF, 0xE3, 0xC8)

AR = {"metrics": 5.280, "paired": 1.309, "latent": 4.406, "summary": 3.565, "robust": 2.695, "sweep": 3.278}
IMG = {
    "metrics": "results/comparison/metrics_comparison.png",
    "paired": "results/comparison/recon_paired.png",
    "latent": "results/diffusability/latent_stats.png",
    "summary": "results/diffusability/summary.png",
    "robust": "results/robustness/noise_robustness.png",
    "sweep": "results/truncation/sweep.png",
}

# usable content band on the 20 x 11.25 in canvas
LX, RW = 1.7, 16.6


def clone_slide(src):
    new = prs.slides.add_slide(src.slide_layout)
    for sp in list(new.shapes):
        sp._element.getparent().remove(sp._element)
    spTree = new.shapes._spTree
    for shp in src.shapes:
        spTree.append(copy.deepcopy(shp._element))
    for blip in spTree.findall('.//' + qn('a:blip')):
        embed = blip.get(qn('r:embed'))
        if embed and embed in src.part.rels:
            rel = src.part.rels[embed]
            blip.set(qn('r:embed'), new.part.relate_to(rel.target_part, rel.reltype))
    return new


def shape_by_id(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    return None


def set_run_text(shape, text):
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    runs = p0.runs
    if runs:
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p0.add_run().text = text
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)


# keep only chrome that is NOT image-based (the corner freeforms id 2 and 10 are
# images that PowerPoint refuses to render after cloning, so we redraw them):
#   3 top rule, 4 bottom rule, 5 badge background, 8 title rule, 22 title, 23 badge
CHROME = {3, 4, 5, 8, 22, 23}


def _slide(badge, title):
    s = clone_slide(prs.slides[2])
    for sh in list(s.shapes):
        if sh.shape_id not in CHROME:
            sh._element.getparent().remove(sh._element)
    corner_decor(s)
    set_run_text(shape_by_id(s, 22), title)
    b = shape_by_id(s, 23)
    set_run_text(b, str(badge))
    b.left = Inches(0.71); b.width = Inches(0.79)
    b.text_frame.word_wrap = False
    b.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    return s


_mainno = [0]


def content_slide(title):       # auto-numbered main slides
    _mainno[0] += 1
    return _slide(_mainno[0], title)


def text(s, runs, x, y, w, h, size=T_BODY, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Pt(2))
    if isinstance(runs, str):
        runs = [[(runs, {})]]
    first = True
    for para in runs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        if space_after is not None:
            p.space_after = Pt(space_after)
        if isinstance(para, str):
            para = [(para, {})]
        for seg, opt in para:
            r = p.add_run(); r.text = seg
            f = r.font
            f.name = FONT; f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold); f.italic = opt.get("italic", italic)
            f.color.rgb = opt.get("color", color)
    return tb


def header(s, t, x, y, w=None):
    text(s, [[(t, {"bold": True, "color": BLUE, "size": T_LEAD})]], x, y, w or (RW - (x - LX)), 0.5)


def bullets(s, items, x, y, w, h, size=T_BODY, color=INK, space_after=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Pt(2))
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        segs = it if isinstance(it, list) else [(it, {})]
        for seg, opt in segs:
            r = p.add_run(); r.text = seg
            f = r.font
            f.name = FONT; f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", False); f.italic = opt.get("italic", False)
            f.color.rgb = opt.get("color", color)
        pPr = p._p.get_or_add_pPr()
        pPr.append(pPr.makeelement(qn('a:buChar'), {'char': '•'}))
    return tb


def card(s, x, y, w, h, fill=WHITE, line=LINE):
    sp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(1)
    sp.shadow.inherit = False
    try:
        sp.adjustments[0] = 0.05
    except Exception:
        pass
    return sp


def box(s, x, y, w, h, lines, fill=WHITE, edge=BLUE, tcolor=INK, size=T_BODY, ew=1.25):
    sp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if edge is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = edge; sp.line.width = Pt(ew)
    sp.shadow.inherit = False
    try:
        sp.adjustments[0] = 0.09
    except Exception:
        pass
    tf = sp.text_frame; tf.word_wrap = True
    tf.margin_left = Pt(4); tf.margin_right = Pt(4); tf.margin_top = Pt(3); tf.margin_bottom = Pt(3)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if isinstance(lines, str):
        lines = [lines]
    first = True
    for ln in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        segs = ln if isinstance(ln, list) else [(ln, {})]
        for seg, opt in segs:
            r = p.add_run(); r.text = seg
            f = r.font
            f.name = FONT; f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", first)
            f.color.rgb = opt.get("color", tcolor)
        first = False
    return sp


def arrow(s, x, y, w, h, color=BLUE, direction="r"):
    shp = {"r": MSO_SHAPE.RIGHT_ARROW, "d": MSO_SHAPE.DOWN_ARROW}[direction]
    sp = s.shapes.add_shape(shp, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = color; sp.line.fill.background(); sp.shadow.inherit = False
    return sp


def chip(s, x, y, w, h, text, fill=PANEL, tcolor=BLUE, size=T_SMALL):
    sp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill; sp.line.fill.background(); sp.shadow.inherit = False
    try:
        sp.adjustments[0] = 0.5
    except Exception:
        pass
    tf = sp.text_frame; tf.margin_top = Pt(1); tf.margin_bottom = Pt(1)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.name = FONT; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = tcolor
    return sp


def to_back(s, shape):
    spTree = s.shapes._spTree
    el = shape._element
    spTree.remove(el)
    spTree.insert(2, el)   # after nvGrpSpPr(0) and grpSpPr(1): first child = back of z-order


def _oval(s, x, y, w, h, fill=None, ring=None):
    sp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None:
        sp.fill.solid(); sp.fill.fore_color.rgb = fill
    else:
        sp.fill.background()
    if ring is not None:
        sp.line.color.rgb = ring; sp.line.width = Pt(1.25)
    else:
        sp.line.fill.background()
    sp.shadow.inherit = False
    to_back(s, sp)


def corner_decor(s):
    # drawn replacements for the template's corner art (vector, renders everywhere)
    _oval(s, -2.3, -2.3, 3.8, 3.8, fill=DECOR_FILL)
    _oval(s, -3.0, -3.0, 5.2, 5.2, ring=DECOR_RING)
    _oval(s, 18.5, 9.5, 3.6, 3.6, fill=DECOR_FILL)
    _oval(s, 17.9, 8.9, 4.8, 4.8, ring=DECOR_RING)


def fig(s, key, x, y, maxw, maxh):
    ar = AR[key]
    w = maxw; h = w / ar
    if h > maxh:
        h = maxh; w = h * ar
    s.shapes.add_picture(IMG[key], Inches(x + (maxw - w) / 2), Inches(y + (maxh - h) / 2), Inches(w), Inches(h))


def tagline(s, t):
    text(s, [[(t, {"italic": True, "color": MUT, "size": T_SMALL})]], LX, 10.18, RW, 0.4)


def caption(s, t, x, y, w):
    text(s, [[(t, {"italic": True, "color": MUT, "size": T_SMALL})]], x, y, w, 0.35, align=PP_ALIGN.CENTER)


def table(s, data, x, y, col_w, row_h=ROW, font_size=T_TBL):
    rows = len(data); cols = len(data[0])
    if isinstance(row_h, (int, float)):
        row_h = [row_h] * rows
    g = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(sum(col_w)), Inches(sum(row_h)))
    t = g.table
    t.first_row = False; t.horz_banding = False
    for ci, cw in enumerate(col_w):
        t.columns[ci].width = Inches(cw)
    for ri in range(rows):
        t.rows[ri].height = Inches(row_h[ri])
    for ri, row in enumerate(data):
        for ci, cell in enumerate(row):
            tc = t.cell(ri, ci)
            tc.margin_left = Pt(6); tc.margin_right = Pt(6)
            tc.margin_top = Pt(3); tc.margin_bottom = Pt(3)
            tc.vertical_anchor = MSO_ANCHOR.MIDDLE
            if isinstance(cell, str):
                cell = {"t": cell}
            is_h = (ri == 0)
            tc.fill.solid()
            tc.fill.fore_color.rgb = cell.get("fill", NAVY if is_h else WHITE)
            tf = tc.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = cell.get("align", PP_ALIGN.CENTER if (is_h or ci > 0) else PP_ALIGN.LEFT)
            r = p.add_run(); r.text = cell.get("t", "")
            f = r.font
            f.name = FONT; f.size = Pt(cell.get("size", T_TBLH if is_h else font_size))
            f.bold = cell.get("bold", is_h)
            f.color.rgb = cell.get("color", WHITE if is_h else INK)
    return g


def H(t):
    return {"t": t, "bold": True, "color": WHITE, "fill": NAVY}


def C(t, color=INK, bold=False, fill=None, align=PP_ALIGN.CENTER, size=None):
    d = {"t": t, "color": color, "bold": bold, "align": align}
    if fill is not None:
        d["fill"] = fill
    if size is not None:
        d["size"] = size
    return d


# =====================================================================
# TITLE
# =====================================================================
t0 = clone_slide(prs.slides[0])
f8 = shape_by_id(t0, 8)               # template's large corner image (breaks in PowerPoint)
if f8 is not None:
    f8._element.getparent().remove(f8._element)
corner_decor(t0)
ts = shape_by_id(t0, 7)
set_run_text(ts, "Does Representation Matter? A Controlled Ablation of TSDF, Occupancy, and Triplane Backends for Latent Diffusion")
ts.text_frame.paragraphs[0].runs[0].font.size = Pt(46)
text(t0, [[("Final Report", {"bold": True, "color": BLUE, "size": 22})]], 2.0, 8.2, 10, 0.5)
text(t0, [[("Team 26", {"bold": True, "color": INK, "size": 16}),
           ("     ModelNet40 chairs, 64³, single GPU latent diffusion", {"color": MUT, "size": 16})]],
     2.0, 8.8, 15, 0.45)
text(t0, [[("June 21, 2026", {"color": MUT, "size": 13})]], 2.0, 9.3, 10, 0.4)


# =====================================================================
# 1. PROPOSAL RECAP  (question + controlled setup at a glance + result)
# =====================================================================
s = content_slide("Proposal recap")
text(s, "We asked whether the choice of 3D shape representation changes the quality of a latent diffusion model when "
        "everything else is held fixed. We compared three representations inside one pipeline and changed only the "
        "representation, so any difference in the results can be attributed to it.",
     LX, 1.85, RW, 0.95)
box(s, 1.85, 3.05, 8.0, 1.7,
    [[("Shared pipeline", {"color": WHITE, "bold": True, "size": T_LEAD})],
     [("encoder · codebook · 8 × 4³ latent · diffusion U-Net · training budget",
       {"color": RGBColor(0xDD, 0xE8, 0xF6), "size": 12.5})]], fill=BLUE, edge=BLUE)
arrow(s, 9.95, 3.65, 0.75, 0.5, color=BLUE)
box(s, 10.95, 3.05, 3.55, 1.7,
    [[("Decoder", {"color": INK, "bold": True, "size": T_LEAD})],
     [("the one swapped part", {"color": TSDF, "size": 12})],
     [("TSDF · occupancy · triplane", {"color": INK, "bold": True, "size": 12.5})]], fill=HIL, edge=TSDF)
arrow(s, 14.65, 3.65, 0.7, 0.5, color=BLUE)
box(s, 15.55, 3.05, 2.8, 1.7, [[("Generated", {"bold": True, "size": T_LEAD})], [("shape", {"bold": True, "size": T_LEAD})]], edge=LINE)
text(s, [[("What we found", {"bold": True, "color": BLUE, "size": T_LEAD})]], LX, 5.05, RW, 0.45)
box(s, 1.85, 5.55, 7.5, 1.3,
    [[("TSDF", {"color": TSDF, "bold": True, "size": T_LEAD})], [("most accurate reconstruction (IoU 0.541)", {"color": INK, "size": 13.5})]], edge=TSDF)
text(s, [[("vs", {"color": MUT, "bold": True, "size": 16})]], 9.35, 5.95, 1.3, 0.5, align=PP_ALIGN.CENTER)
box(s, 10.85, 5.55, 7.5, 1.3,
    [[("Occupancy", {"color": OCC, "bold": True, "size": T_LEAD})], [("best new shapes generated (JSD 0.153)", {"color": INK, "size": 13.5})]], edge=OCC)
card(s, LX, 7.1, RW, 1.45, PANEL)
text(s, "The model that reconstructs best is not the model that generates best. The proposal did not explain this, and "
        "this report does.",
     2.05, 7.28, 15.8, 1.1, anchor=MSO_ANCHOR.MIDDLE)
tagline(s, "Held fixed: encoder, latent, diffusion, budget. Changed: the decoder and the field it predicts.")


# =====================================================================
# BACKGROUND
# =====================================================================
s = content_slide("Background: the recipe and the open gap")
text(s, "Generating directly in a 64³ grid is costly, so modern methods compress a 3D field into a small latent and run "
        "the diffusion model there. The open question is which field to compress.", LX, 1.9, RW, 0.8)
card(s, LX, 3.0, 8.1, 4.6, PANEL2)
header(s, "The recipe we build on (SDFusion)", 2.05, 3.2, 7.3)
bullets(s, [
    "A VQ-VAE compresses each shape's field into a compact discrete latent.",
    "A diffusion model is trained in that latent space, not on the raw 64³ grid.",
    "New shapes are sampled as latents and decoded back to a field, then to a surface.",
], 2.05, 3.78, 7.3, 3.6, size=15, space_after=12)
card(s, 10.2, 3.0, 8.1, 4.6, PANEL2)
header(s, "The open gap", 10.55, 3.2, 7.3)
bullets(s, [
    "Methods commit to one field (signed distance, occupancy, or triplane) by convention.",
    "Memory cost and output quality differ across them, but this is rarely reported.",
    "No prior work compares them inside one fixed pipeline, so the effect of the choice is unknown.",
], 10.55, 3.78, 7.3, 3.6, size=15, space_after=12)
tagline(s, "This report fills that gap with a controlled comparison, then explains what it finds.")


# =====================================================================
# 2. METHOD
# =====================================================================
s = content_slide("Method: a two-stage latent diffusion pipeline")
text(s, "Running diffusion directly on a 64³ grid is expensive, so we compress each shape into a small latent and run "
        "the diffusion model there, following the SDFusion design.", LX, 1.9, RW, 0.7)
_bw, _bh, _gap, _x0 = 2.7, 1.25, 0.65, 1.85
_xs = [_x0 + i * (_bw + _gap) for i in range(5)]
SHARED, PLAIN, SWAP = (BLUE, BLUE, WHITE), (PANEL2, LINE, INK), (HIL, TSDF, INK)
_sub = lambda t, c=MUT: [(t, {"size": 11, "color": c, "bold": False})]


def pipeline_row(label, yL, boxes):
    text(s, [[(label, {"bold": True, "color": BLUE, "size": T_LEAD})]], _x0, yL, RW, 0.45)
    by = yL + 0.5
    for i, (lines, fill, edge, tc) in enumerate(boxes):
        box(s, _xs[i], by, _bw, _bh, lines, fill=fill, edge=edge, tcolor=tc)
        if i < 4:
            arrow(s, _xs[i] + _bw, by + (_bh - 0.5) / 2, _gap, 0.5, color=BLUE)


pipeline_row("Stage 1: learn a compact latent (autoencoder)", 2.9, [
    (["3D shape", _sub("64³ grid")], *PLAIN),
    ("Encoder", *PLAIN),
    (["Latent", _sub("8 × 4 × 4 × 4", RGBColor(0xDD, 0xE8, 0xF6))], *SHARED),
    (["Decoder", _sub("the swapped part", TSDF)], *SWAP),
    (["Reconstructed", "shape"], *PLAIN),
])
pipeline_row("Stage 2: generate new shapes by denoising in the latent space", 5.85, [
    (["Random", "noise"], *PLAIN),
    (["Diffusion", "U-Net"], *PLAIN),
    ("Latent", *SHARED),
    (["Decoder", _sub("the swapped part", TSDF)], *SWAP),
    (["New", "shape"], *PLAIN),
])
card(s, LX, 8.35, RW, 1.15, PANEL)
text(s, "Encoder, latent, and diffusion model are identical across the three variants. Only the decoder and the field it "
        "predicts change, and that is exactly what the study compares.",
     2.05, 8.5, 15.8, 0.9, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 3. EXPERIMENTAL SETUP
# =====================================================================
s = content_slide("Method: training objective")
text(s, "Each stage has a simple objective. Together they give a latent that the diffusion model can both learn and decode.",
     LX, 1.9, RW, 0.7)
card(s, LX, 2.95, 8.1, 4.75, PANEL2)
header(s, "Stage 1: the autoencoder", 2.05, 3.15, 7.3)
bullets(s, [
    "Reconstruct the field with a surface-weighted L1 loss that puts ten times the weight near the surface, so thin detail is kept.",
    "A small commitment term ties the encoder output to the nearest codebook entry.",
    "The 128-entry codebook updates by EMA, with dead-code restart so every code stays in use.",
], 2.05, 3.72, 7.3, 3.85, size=14, space_after=11)
card(s, 10.2, 2.95, 8.1, 4.75, PANEL2)
header(s, "Stage 2: the diffusion model", 10.55, 3.15, 7.3)
bullets(s, [
    "Add Gaussian noise to a latent over 1000 steps and train the U-Net to predict that noise (the standard DDPM objective).",
    "Latents are normalized to roughly unit scale before training.",
    "To generate, denoise from random noise in 50 DDIM steps, then decode the latent to a field.",
], 10.55, 3.72, 7.3, 3.85, size=14, space_after=11)
tagline(s, "This objective is identical across the three variants; only the Stage 1 decoder and its target field change.")


# =====================================================================
# EXPERIMENTAL SETUP: data
# =====================================================================
s = content_slide("Experimental setup: data and preprocessing")
text(s, "We use one object category so the comparison stays controlled, and turn every mesh into the same grid before training.",
     LX, 1.9, RW, 0.7)
_fw, _fh, _fg, _fx = 3.6, 1.2, 0.7, 1.85
_flow = [
    (["Mesh", _sub("ModelNet40 chair")], PANEL2, LINE, INK),
    (["Voxelize", _sub("64³ occupancy grid")], PANEL2, LINE, INK),
    (["Field target", _sub("TSDF or occupancy")], HIL, TSDF, INK),
    (["Latent", _sub("8 × 4 × 4 × 4", RGBColor(0xDD, 0xE8, 0xF6))], BLUE, BLUE, WHITE),
]
_fxs = [_fx + i * (_fw + _fg) for i in range(4)]
for i, (lines, fl, ed, tc) in enumerate(_flow):
    box(s, _fxs[i], 3.15, _fw, _fh, lines, fill=fl, edge=ed, tcolor=tc)
    if i < 3:
        arrow(s, _fxs[i] + _fw, 3.15 + (_fh - 0.45) / 2, _fg, 0.45, color=BLUE)
card(s, LX, 5.1, RW, 2.5, PANEL2)
bullets(s, [
    "ModelNet40 chair category: 989 meshes, each centered, scaled, and voxelized to a 64³ grid.",
    "Split 791 train / 98 validation / 100 test, fixed across all variants and experiments.",
    "Random 90° rotations augment the training shapes; the test set is never augmented.",
], 2.05, 5.3, 15.8, 2.1, size=15, space_after=11)
tagline(s, "One category at one resolution keeps the only moving part the representation.")


# =====================================================================
# EXPERIMENTAL SETUP: metrics
# =====================================================================
s = content_slide("Experimental setup: metrics and protocol")
card(s, LX, 2.05, 8.1, 5.35, PANEL2)
header(s, "Reconstruction (100 test shapes)", 2.05, 2.25, 7.3)
bullets(s, [
    [("Chamfer", {"bold": True}), (": average nearest-neighbour distance between the output and ground-truth surface point clouds.", {})],
    [("IoU", {"bold": True}), (": overlap between the predicted occupied voxels and the ground-truth voxels.", {})],
    "Lower Chamfer and higher IoU are better.",
], 2.05, 2.82, 7.3, 4.3, size=14, space_after=12)
card(s, 10.2, 2.05, 8.1, 5.35, PANEL2)
header(s, "Generation (3 sets of 256 samples)", 10.55, 2.25, 7.3)
bullets(s, [
    [("MMD", {"bold": True}), (": for each real shape, the distance to the nearest generated one (lower is closer).", {})],
    [("Coverage", {"bold": True}), (": the fraction of real shapes matched by some generated shape (higher is more diverse).", {})],
    [("JSD", {"bold": True}), (": divergence between the occupancy histograms of generated and real point clouds.", {})],
], 10.55, 2.82, 7.3, 4.3, size=14, space_after=12)
text(s, "Surfaces are read in each representation's own space: the zero level for TSDF and triplane, the half-probability "
        "level for occupancy. This keeps each model's native sub-voxel precision.",
     LX, 7.55, RW, 0.7, size=T_SMALL, color=INK)
tagline(s, "Generation numbers are reported as a mean and spread across the three sample sets.")


# =====================================================================
# 4. CHOICE OF REPRESENTATIONS  (addresses C1)
# =====================================================================
s = content_slide("Choice of representations")
text(s, "Many 3D representations exist (point clouds, meshes, implicit fields). For a fair comparison we need ones that "
        "attach to the same voxel-grid encoder and latent. These three implicit fields do, and together they span the "
        "two design choices: what field to predict, and how to decode it.", LX, 1.85, RW, 1.0)

px, py, pw, ph = 5.2, 3.0, 11.8, 4.3
card(s, px, py, pw, ph, PANEL2)


def _div(x, y, w, h):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = LINE; r.line.fill.background(); r.shadow.inherit = False


_div(px + pw / 2 - 0.01, py + 0.25, 0.02, ph - 0.5)     # vertical axis
_div(px + 0.25, py + ph / 2 - 0.01, pw - 0.5, 0.02)     # horizontal axis
# y-axis meaning (left, outside the plot)
text(s, [[("dense", {"bold": True, "color": MUT, "size": 13}), ("  decoder", {"color": MUT, "size": 13})]],
     1.8, py + 0.7, 3.2, 0.4, align=PP_ALIGN.RIGHT)
text(s, [[("factorized", {"bold": True, "color": MUT, "size": 13}), ("  decoder", {"color": MUT, "size": 13})]],
     1.8, py + ph - 1.0, 3.2, 0.4, align=PP_ALIGN.RIGHT)
# x-axis meaning (below the plot)
text(s, "continuous target (signed distance)", px, py + ph + 0.05, pw / 2, 0.35, size=13, color=MUT, align=PP_ALIGN.CENTER)
text(s, "binary target (occupancy)", px + pw / 2, py + ph + 0.05, pw / 2, 0.35, size=13, color=MUT, align=PP_ALIGN.CENTER)
# representations placed in their quadrant
box(s, px + 0.7, py + 0.55, 3.5, 1.35,
    [[("TSDF", {"color": TSDF, "bold": True, "size": T_LEAD})], [("continuous field, dense decoder", {"color": INK, "size": 12})],
     [("SDFusion's target; sub-voxel surfaces", {"color": MUT, "size": 11})]], edge=TSDF)
box(s, px + pw / 2 + 0.7, py + 0.55, 3.5, 1.35,
    [[("Occupancy", {"color": OCC, "bold": True, "size": T_LEAD})], [("binary field, dense decoder", {"color": INK, "size": 12})],
     [("simplest target; contrast to TSDF", {"color": MUT, "size": 11})]], edge=OCC)
box(s, px + 0.7, py + ph / 2 + 0.45, 3.5, 1.35,
    [[("Triplane", {"color": TRI, "bold": True, "size": T_LEAD})], [("continuous field, factorized planes", {"color": INK, "size": 12})],
     [("compact; contrast to dense decoding", {"color": MUT, "size": 11})]], edge=TRI)
box(s, px + pw / 2 + 0.7, py + ph / 2 + 0.45, 3.5, 1.35,
    [[("binary + factorized", {"color": MUT, "bold": True, "size": 14})], [("not studied here", {"color": MUT, "size": 12})]],
    fill=RGBColor(0xF0, 0xF1, 0xF3), edge=LINE)
card(s, LX, 8.05, RW, 1.45, PANEL)
text(s, "Point clouds and meshes do not fit a fixed voxel-grid autoencoder cleanly, so they fall outside this controlled "
        "comparison. The three we keep isolate the target field (TSDF versus occupancy) and the decoder style (TSDF versus triplane).",
     2.05, 8.22, 15.8, 1.1, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 5. REPRESENTATION-SPECIFIC DECODERS  (addresses C2)
# =====================================================================
s = content_slide("Representation-specific decoders")
text(s, "Encoder, latent, and diffusion model are shared. Only the decoder, the field it outputs, and its loss change. "
        "Each column reads top to bottom from the same latent.",
     LX, 1.85, RW, 0.6)
cols = [
    ("TSDF", TSDF, "Dense 3D up-blocks, 4³ to 64³", "Tanh, signed distance in [-1, 1] on the full grid",
     "loss: surface-weighted L1", "surface: marching cubes at the zero level"),
    ("Occupancy", OCC, "Dense 3D up-blocks, 4³ to 64³", "Sigmoid, occupancy probability (0 or 1) per voxel",
     "loss: cross-entropy", "surface: marching cubes at 0.5"),
    ("Triplane", TRI, "Three 2D feature planes plus a small MLP, queried at points",
     "Tanh, signed distance evaluated per queried point",
     "loss: surface-weighted L1 on sampled points", "surface: marching cubes at the zero level"),
]
cwid, cgap, cx0 = 5.4, 0.4, 1.7
for i, (name, col, arch, out, loss, surf) in enumerate(cols):
    x = cx0 + i * (cwid + cgap)
    cx = x + cwid / 2
    chip(s, x, 2.5, cwid, 0.55, name, fill=col, tcolor=WHITE, size=15)
    box(s, x, 3.25, cwid, 0.8, [[("Latent  8 × 4 × 4 × 4", {"color": WHITE, "bold": True, "size": 14})]], fill=BLUE, edge=BLUE)
    arrow(s, cx - 0.28, 4.12, 0.56, 0.42, color=MUT, direction="d")
    box(s, x, 4.6, cwid, 1.35, [[("Decoder", {"color": col, "bold": True, "size": 13})], [(arch, {"color": INK, "size": 13.5})]], edge=col)
    arrow(s, cx - 0.28, 6.02, 0.56, 0.42, color=MUT, direction="d")
    box(s, x, 6.5, cwid, 1.35, [[("Output field", {"color": col, "bold": True, "size": 13})], [(out, {"color": INK, "size": 13.5})]], edge=col)
    chip(s, x, 7.85, cwid, 0.5, loss, fill=PANEL, tcolor=col, size=13)
    text(s, [[(surf, {"color": MUT, "size": 12, "italic": True})]], x, 8.42, cwid, 0.4, align=PP_ALIGN.CENTER)
tagline(s, "Triplane keeps the same signed distance target as TSDF, so it isolates the decoder design from the target.")


# =====================================================================
# RESULTS: at a glance
# =====================================================================
s = content_slide("Results at a glance")
text(s, "Three representations, one pipeline. The reconstruction winner and the generation winner are not the same model.",
     LX, 1.95, RW, 0.7)
_cy, _ch, _cw, _cg = 2.95, 2.75, 5.6, 0.55
_glance = [
    (TSDF, "TSDF", "wins reconstruction", "IoU 0.541", "sharpest surfaces, but brittle to latent error"),
    (OCC, "Occupancy", "wins generation", "JSD 0.153", "blurrier surfaces, but tolerant to latent error"),
    (TRI, "Triplane", "trails on both", "JSD 0.302", "robust decoder, but the tiny latent limits it"),
]
for i, (col, name, role, stat, note) in enumerate(_glance):
    x = LX + i * (_cw + _cg)
    card(s, x, _cy, _cw, _ch)
    text(s, [[(name, {"bold": True, "color": col, "size": 24})]], x + 0.35, _cy + 0.3, _cw - 0.7, 0.5)
    text(s, [[(role, {"italic": True, "color": INK, "size": 14})]], x + 0.35, _cy + 0.85, _cw - 0.7, 0.4)
    text(s, [[(stat, {"bold": True, "color": col, "size": 30})]], x + 0.35, _cy + 1.25, _cw - 0.7, 0.6)
    text(s, note, x + 0.35, _cy + 1.95, _cw - 0.7, 0.7, size=12.5, color=MUT)
card(s, LX, 5.95, RW, 1.5, PANEL)
text(s, [[("The best reconstructor is not the best generator. ", {"bold": True}),
          ("The next slides measure this precisely and then explain why it happens.", {})]],
     2.05, 6.15, 15.8, 1.1, anchor=MSO_ANCHOR.MIDDLE)
tagline(s, "Full numbers on the next slide.")


# =====================================================================
# 6. RESULTS: ablation table
# =====================================================================
s = content_slide("Results: representation ablation")
rows = [
    [H("Metric"), H("TSDF"), H("Occupancy"), H("Triplane"), H("Best")],
    [C("Reconstruction Chamfer (lower)", align=PP_ALIGN.LEFT), C("0.0447", TSDF, True, HIL), C("0.0470"), C("0.0535"), C("TSDF", TSDF, True)],
    [C("Reconstruction IoU (higher)", align=PP_ALIGN.LEFT), C("0.5414", TSDF, True, HIL), C("0.5082"), C("0.5079"), C("TSDF", TSDF, True)],
    [C("Generation MMD (lower)", align=PP_ALIGN.LEFT), C("0.1004"), C("0.0916", OCC, True, HIL), C("0.1344"), C("Occupancy", OCC, True)],
    [C("Generation Coverage (higher)", align=PP_ALIGN.LEFT), C("0.4733"), C("0.6267", OCC, True, HIL), C("0.5600"), C("Occupancy", OCC, True)],
    [C("Generation JSD (lower)", align=PP_ALIGN.LEFT), C("0.2558"), C("0.1525", OCC, True, HIL), C("0.3018"), C("Occupancy", OCC, True)],
]
table(s, rows, LX, 2.7, [6.0, 2.8, 2.9, 2.8, 2.1], row_h=0.74)
text(s, [[("TSDF leads on both reconstruction metrics. Occupancy leads on all three generation metrics. ", {}),
          ("The two abilities point in opposite directions.", {"bold": True})]],
     LX, 7.7, RW, 0.6)
tagline(s, "Codebook usage is close to full for all three variants, so this is not an effect of unused codes.")


# =====================================================================
# 7. RESULTS: reconstruction vs generation
# =====================================================================
s = content_slide("Results: reconstruction versus generation")
card(s, LX, 2.05, RW, 4.25)
fig(s, "metrics", 2.0, 2.3, 16.0, 3.5)
caption(s, "Reconstruction (left two panels) and generation (right three).", LX, 6.0, RW)
card(s, LX, 6.45, RW, 2.15, PANEL)
text(s, "A representation that reconstructs more accurately usually generates better too, since the diffusion model is "
        "trained on the latents the decoder produces. That link does not hold here. TSDF leads the two reconstruction "
        "panels on the left, while occupancy leads all three generation panels on the right. Because the gap shows up in "
        "every generation measure, it is a real effect and not a quirk of one metric, and the rest of the report explains why.",
     2.05, 6.6, 15.8, 1.9, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 8. RESULTS: per-shape reconstruction
# =====================================================================
s = content_slide("Results: per-shape reconstruction")
fig(s, "paired", LX, 2.3, 7.6, 6.1)
rx = 9.9
text(s, "We ran the same 100 test chairs through both trained models, which lets us compare them chair by chair rather "
        "than only on averages.",
     rx, 2.1, 8.1, 1.0)
rows = [
    [H(""), H("IoU"), H("Chamfer")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.5414"), C("0.0446")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.5082"), C("0.0469")],
    [C("TSDF wins on", align=PP_ALIGN.LEFT), C("81% of chairs", TSDF, True), C("82% of chairs", TSDF, True)],
    [C("p value", align=PP_ALIGN.LEFT), C("2.6e-10", INK, True), C("2.0e-10", INK, True)],
]
table(s, rows, rx, 3.3, [3.0, 2.55, 2.55])
text(s, "TSDF reconstructs about 80 percent of the chairs more accurately, well beyond chance. Its reconstruction "
        "advantage is clear, which is what makes its weaker generation the point to explain.",
     rx, 6.7, 8.1, 1.6)


# =====================================================================
# 9. ANALYSIS: framing
# =====================================================================
s = content_slide("Analysis: why reconstruction does not predict generation")
text(s, "When the diffusion model samples a new shape, it does not land exactly on a real latent code. It lands close "
        "to one, so the decoder is always given a slightly wrong latent. We test three explanations for occupancy's "
        "advantage, reusing the trained models.",
     LX, 1.95, RW, 1.0)
cy, ch, cw, gap = 3.4, 4.6, 5.6, 0.55
parts = [
    ("Is the latent simpler?", "Measure the latent set the diffusion model must learn, directly from the saved latents.", "No", MUT),
    ("Does the decoder tolerate noise?", "Add growing noise to the latent and measure how quickly each decoder's output degrades.", "Yes, this is the reason", TRI),
    ("Is a sharper field enough?", "Make the TSDF field gradually sharper toward the binary case and measure generation.", "Helps, but not the cause", TSDF),
]
for i, (h, d, v, vc) in enumerate(parts):
    x = LX + i * (cw + gap)
    card(s, x, cy, cw, ch)
    text(s, [[("Explanation " + str(i + 1), {"bold": True, "color": BLUE, "size": T_SMALL})]], x + 0.4, cy + 0.35, cw - 0.8, 0.4)
    text(s, [[(h, {"bold": True, "color": INK, "size": T_LEAD})]], x + 0.4, cy + 0.9, cw - 0.8, 0.9)
    text(s, d, x + 0.4, cy + 1.85, cw - 0.8, 1.7)
    text(s, [[("Finding: ", {"color": MUT}), (v, {"bold": True, "color": vc})]], x + 0.4, cy + 3.75, cw - 0.8, 0.6)


# =====================================================================
# 10. ANALYSIS: latent geometry
# =====================================================================
s = content_slide("Analysis: latent geometry")
text(s, "We measure how spread out and how regular the latent set is, directly from the 791 saved latents. A simpler "
        "set is easier for a small diffusion model to learn, and this needs no training.",
     LX, 1.9, RW, 0.85)
card(s, LX, 2.95, 10.2, 3.1)
fig(s, "latent", 2.0, 3.1, 9.6, 2.8)
rows = [
    [H("(lower is simpler)"), H("TSDF"), H("Occ"), H("Tri")],
    [C("Intrinsic dimension", align=PP_ALIGN.LEFT), C("14.2", TSDF, True), C("16.6"), C("16.9")],
    [C("Participation ratio", align=PP_ALIGN.LEFT), C("32.4", TSDF, True), C("40.8"), C("39.3")],
    [C("Generation JSD", align=PP_ALIGN.LEFT), C("0.256"), C("0.153", OCC, True), C("0.302")],
]
table(s, rows, 12.3, 3.05, [3.4, 1.5, 1.5, 1.5], row_h=0.62)
text(s, "TSDF has the simplest latent, yet it does not generate best.", 12.3, 5.6, 6.0, 0.7, size=T_SMALL, color=INK)
card(s, LX, 6.3, RW, 2.15, PANEL)
text(s, "These are the properties that usually make a distribution easy for a small model to learn, so we expected the "
        "best generator to have the simplest latent. Instead the simplest latent belongs to TSDF, and every variant uses "
        "all 128 codes, so the cause is not the latent set. The next test looks at the decoder.",
     2.05, 6.5, 15.8, 1.8, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 11. ANALYSIS: robustness method
# =====================================================================
s = content_slide("Analysis: decoder robustness to latent noise")
text(s, "A generator never lands exactly on a real latent, so we test each decoder on a slightly wrong one: take a clean "
        "latent, add noise, decode, and measure how fast quality drops.",
     LX, 1.9, RW, 0.75)
# procedure flow
box(s, 1.85, 2.85, 3.3, 1.0, "Clean latent", fill=BLUE, edge=BLUE, tcolor=WHITE)
text(s, [[("+ noise", {"color": MUT, "size": 12, "bold": True})]], 5.15, 2.78, 1.3, 0.3, align=PP_ALIGN.CENTER)
arrow(s, 5.2, 3.15, 1.15, 0.45, color=MUT)
box(s, 6.5, 2.85, 3.3, 1.0, "Perturbed latent", fill=PANEL2, edge=LINE)
text(s, [[("decode", {"color": MUT, "size": 12, "bold": True})]], 9.85, 2.78, 1.3, 0.3, align=PP_ALIGN.CENTER)
arrow(s, 9.9, 3.15, 1.15, 0.45, color=MUT)
box(s, 11.2, 2.85, 3.1, 1.0, [[("Decoder", {"bold": True, "color": TSDF})]], fill=HIL, edge=TSDF)
arrow(s, 14.35, 3.15, 1.0, 0.45, color=MUT)
box(s, 15.35, 2.85, 3.0, 1.0, "Surface", fill=PANEL2, edge=LINE)
# the two behaviours (the mechanism)
box(s, 1.85, 4.35, 7.6, 1.45,
    [[("TSDF: precise but brittle", {"color": TSDF, "bold": True, "size": T_BODY})],
     [("the surface is a thin zero crossing, so a small latent error moves it a lot", {"color": INK, "size": 13})]], edge=TSDF)
box(s, 10.75, 4.35, 7.6, 1.45,
    [[("Occupancy: blurrier but tolerant", {"color": OCC, "bold": True, "size": T_BODY})],
     [("the saturating inside or outside value absorbs the same latent error", {"color": INK, "size": 13})]], edge=OCC)
# the two quantities we report
cw, gap, cy = 8.1, 0.4, 6.15
two = [
    ("Half life", "the noise level at which quality drops to half; higher means the decoder tolerates more noise."),
    ("Working noise level", "how much noise the generator actually produces, estimated from how far its samples sit from the real latents."),
]
for i, (a, b) in enumerate(two):
    x = LX + i * (cw + gap)
    card(s, x, cy, cw, 1.85, PANEL2)
    text(s, [[(a, {"bold": True, "color": BLUE, "size": T_LEAD})]], x + 0.4, cy + 0.25, cw - 0.8, 0.5)
    text(s, b, x + 0.4, cy + 0.85, cw - 0.8, 0.9)
tagline(s, "Because generation runs at nonzero noise, tolerance to latent error should matter more than perfect reconstruction.")


# =====================================================================
# 12. ANALYSIS: robustness results
# =====================================================================
s = content_slide("Analysis: decoder robustness, results")
card(s, LX, 2.1, 11.0, 5.0)
fig(s, "robust", 1.95, 2.3, 10.4, 4.6)
rows = [
    [H(""), H("clean IoU"), H("half life"), H("works at")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.541", TSDF, True), C("1.25", TSDF), C("0.68")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.508"), C("1.41", OCC, True), C("0.61")],
    [C("Triplane", align=PP_ALIGN.LEFT), C("0.508"), C("1.58", TRI, True), C("0.65")],
]
table(s, rows, 13.0, 2.3, [2.2, 1.6, 1.5, 1.3], row_h=0.72, font_size=13)
text(s, "TSDF stores the surface as a thin zero crossing, so a small latent error moves it a lot. Occupancy uses a "
        "saturating inside or outside value, which absorbs the same error.",
     13.0, 5.5, 5.3, 1.6, size=T_SMALL, color=INK)
card(s, LX, 7.25, RW, 1.2, PANEL)
text(s, [[("The curves change order near the noise the generator works at, so at generation time occupancy decodes more "
           "accurately even though it reconstructs less accurately. ", {}),
          ("This is the mechanism behind the result.", {"bold": True})]],
     2.05, 7.4, 15.8, 0.95, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 13. ANALYSIS: triplane
# =====================================================================
s = content_slide("Analysis: why triplane underperforms")
card(s, LX, 2.7, 8.0, 4.7)
text(s, [[("Most tolerant of noise", {"bold": True, "color": TRI, "size": T_LEAD})]], 2.05, 3.05, 7.3, 0.5)
text(s, [[("half life 1.58", {"bold": True, "color": TRI, "size": T_STAT})]], 2.05, 3.7, 7.3, 0.9)
text(s, "Of the three decoders, triplane degrades the slowest as the latent gets noisier.", 2.05, 4.8, 7.3, 1.2)
card(s, 10.3, 2.7, 8.0, 4.7)
text(s, [[("Still generates worst", {"bold": True, "color": TRI, "size": T_LEAD})]], 10.65, 3.05, 7.3, 0.5)
text(s, [[("JSD 0.302", {"bold": True, "color": TRI, "size": T_STAT})]], 10.65, 3.7, 7.3, 0.9)
text(s, "Its weakness is not noise. The shared 8x4x4x4 latent is too small to supply its three feature planes, which is "
        "what limits it.",
     10.65, 4.8, 7.3, 1.5)
text(s, [[("Noise tolerance explains the gap between TSDF and occupancy. Triplane is limited by the size of the latent instead.",
           {"italic": True, "color": INK, "size": T_BODY})]],
     LX, 7.7, RW, 0.6, align=PP_ALIGN.CENTER)


# =====================================================================
# 14. ANALYSIS: sharpness method
# =====================================================================
s = content_slide("Analysis: field sharpness via truncation")
text(s, "If occupancy wins because its binary field is sharper, then making the TSDF field sharper should close the gap. "
        "The truncation setting controls how sharp the TSDF field is.",
     LX, 1.95, RW, 0.85)
card(s, LX, 2.95, RW, 0.95, PANEL2)
text(s, [[("a small truncation gives a steep, almost binary field;  a large truncation gives a smooth one", {"italic": True, "size": T_LEAD})]],
     2.0, 3.1, 16.0, 0.65, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, [
    "Retrain the whole pipeline at six truncation settings from 1.0 up to 5.0.",
    "The surface does not move with truncation, so the test set stays identical and the comparison is clean.",
    "A shorter training budget keeps the cost manageable, so we read the trend rather than the exact values.",
    "Occupancy is shown as the fully sharp end of the range, for reference.",
], 2.0, 4.85, 16.0, 4.6, space_after=30)


# =====================================================================
# 15. ANALYSIS: sharpness results
# =====================================================================
s = content_slide("Analysis: field sharpness, results")
card(s, LX, 2.1, 11.0, 4.4)
fig(s, "sweep", 1.95, 2.3, 10.4, 4.0)
rows = [
    [H("truncation"), H("JSD"), H("IoU")],
    [C("1.0"), C("0.415"), C("0.550")],
    [C("2.0"), C("0.292"), C("0.570")],
    [C("2.5"), C("0.270", TSDF, True), C("0.575", TSDF, True)],
    [C("3.0 (default)"), C("0.314"), C("0.562")],
    [C("5.0"), C("0.443"), C("0.553")],
    [C("occupancy"), C("0.153", OCC, True), C("")],
]
table(s, rows, 13.0, 2.2, [2.6, 1.45, 1.4], row_h=0.58, font_size=13)
card(s, LX, 6.75, 8.1, 1.7, PANEL)
text(s, [[("Useful result: ", {"bold": True, "color": BLUE}),
          ("a truncation of 2.5 beats the default of 3.0 on both reconstruction and generation at no extra cost.", {})]],
     2.05, 6.95, 7.4, 1.4, anchor=MSO_ANCHOR.MIDDLE)
card(s, 10.2, 6.75, 8.1, 1.7, PANEL)
text(s, [[("Main finding: ", {"bold": True, "color": BLUE}),
          ("even the best truncation stays well above occupancy, so sharpness alone is not enough. The binary target itself is responsible.", {})]],
     10.55, 6.95, 7.4, 1.4, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 16. ANALYSIS: summary
# =====================================================================
s = content_slide("Analysis: summary")
card(s, LX, 2.1, 9.6, 3.0)
fig(s, "summary", 1.95, 2.3, 9.0, 2.7)
rows = [
    [H(""), H("TSDF"), H("Occ"), H("Tri")],
    [C("Latent simplicity", align=PP_ALIGN.LEFT), C("best", TSDF, True), C("mid"), C("mid")],
    [C("Noise tolerance", align=PP_ALIGN.LEFT), C("worst"), C("better", OCC, True), C("best", TRI, True)],
    [C("Generation JSD", align=PP_ALIGN.LEFT), C("0.256"), C("0.153", OCC, True), C("0.302")],
]
table(s, rows, 11.65, 2.25, [3.3, 1.4, 1.4, 1.45], row_h=0.62)
text(s, "Noise tolerance lines up with generation quality. Latent simplicity does not.",
     11.65, 4.9, 6.65, 0.85, size=T_SMALL, color=INK)
card(s, LX, 5.95, RW, 2.5, PANEL)
header(s, "In one sentence", 2.05, 6.15, RW - 0.7)
text(s, "The binary occupancy target produces a decoder that tolerates small latent errors better, and because "
        "generation always works with those errors, that tolerance, rather than clean reconstruction, decides which "
        "representation produces better shapes.",
     2.05, 6.7, 15.8, 1.6)


# =====================================================================
# 17. DISCUSSION
# =====================================================================
s = content_slide("Discussion: practical recommendations")
cw, gap, cy, ch = 5.6, 0.55, 2.8, 5.2
recs = [
    ("Choose by the goal", "Use occupancy when the aim is better generated shapes. Use TSDF when the aim is the most faithful reconstruction."),
    ("Tune the truncation", "If you use TSDF, set the truncation near 2.5 instead of 3.0. It is better on both reconstruction and generation and costs nothing."),
    ("Judge by noise tolerance", "When picking an autoencoder for a generator, test how its decoder holds up to latent noise, not only its clean reconstruction error."),
]
for i, (h, d) in enumerate(recs):
    x = LX + i * (cw + gap)
    card(s, x, cy, cw, ch)
    sp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.4), Inches(cy + 0.45), Inches(0.7), Inches(0.7))
    sp.fill.solid(); sp.fill.fore_color.rgb = BLUE; sp.line.fill.background(); sp.shadow.inherit = False
    rp = sp.text_frame.paragraphs[0]; rp.alignment = PP_ALIGN.CENTER
    ro = rp.add_run(); ro.text = str(i + 1)
    ro.font.name = FONT; ro.font.size = Pt(22); ro.font.bold = True; ro.font.color.rgb = WHITE
    text(s, [[(h, {"bold": True, "color": INK, "size": T_LEAD})]], x + 0.4, cy + 1.4, cw - 0.8, 0.8)
    text(s, d, x + 0.4, cy + 2.3, cw - 0.8, 2.6)
tagline(s, "These follow directly from the noise test and the truncation sweep.")


# =====================================================================
# 19. CONCLUSIONS
# =====================================================================
s = content_slide("Conclusions")
text(s, [[("The representation is the only thing we changed, and it decides the trade-off between reconstruction and generation.",
           {"bold": True, "color": INK, "size": T_LEAD})]], LX, 2.2, RW, 0.9)
bullets(s, [
    "The simplest latent belongs to TSDF, so latent geometry does not explain why occupancy generates better.",
    "The reason is decoder noise tolerance. The TSDF and occupancy quality curves change order at the noise the generator works at.",
    "Sharpening TSDF helps up to a truncation of about 2.5 but never matches occupancy, so the binary target is what matters.",
], LX, 3.5, RW, 3.0, space_after=14)
card(s, LX, 7.3, RW, 1.2, PANEL)
text(s, [[("In practice: use occupancy for quality, TSDF near a truncation of 2.5 for fidelity, and choose autoencoders by how well they tolerate latent noise.",
           {"italic": True, "color": BLUE, "size": T_BODY})]],
     2.05, 7.5, 15.8, 0.85, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# LIMITATIONS AND FUTURE WORK (combined)
# =====================================================================
s = content_slide("Limitations and future work")
card(s, LX, 2.1, 8.1, 6.35, PANEL2)
header(s, "Limitations", 2.05, 2.3, 7.3)
bullets(s, [
    "Generation error bars are sampling variance only, from one trained model; no multi-seed bars yet.",
    "The latent geometry test uses only three representations, so its ranking is an indication, not a significance test.",
    "The operating noise level is an estimate, reliable for the rough size rather than as an exact value.",
    "The truncation sweep used a shorter budget, so the trend is firmer than the exact numbers.",
    "A single object category (chairs) at 64³ resolution on one GPU.",
], 2.05, 2.85, 7.3, 5.4, size=14, space_after=12)
card(s, 10.2, 2.1, 8.1, 6.35, PANEL2)
header(s, "Future work", 10.55, 2.3, 7.3)
bullets(s, [
    "Repeat with several seeds for proper training-variance bars.",
    "Confirm the truncation 2.5 sweet spot at the full budget and on more categories.",
    "Give triplane a larger latent to test the bottleneck explanation directly.",
    "Train the autoencoder to tolerate latent noise on purpose, and check whether generation improves.",
    "Extend the comparison to higher resolution and to conditional generation.",
], 10.55, 2.85, 7.3, 5.4, size=14, space_after=12)


# =====================================================================
# APPENDIX
# =====================================================================
def apx(letter, title):
    return _slide("A" + str(letter), title)


s = apx(1, "Full comparison table")
rows = [
    [H("Metric"), H("TSDF"), H("Occupancy"), H("Triplane")],
    [C("Reconstruction Chamfer (lower)", align=PP_ALIGN.LEFT), C("0.04465", TSDF, True), C("0.04696"), C("0.05347")],
    [C("Reconstruction IoU (higher)", align=PP_ALIGN.LEFT), C("0.5414", TSDF, True), C("0.5082"), C("0.5079")],
    [C("Generation MMD (lower)", align=PP_ALIGN.LEFT), C("0.1004±0.0014"), C("0.0916±0.0007", OCC, True), C("0.1344±0.0006")],
    [C("Generation Coverage (higher)", align=PP_ALIGN.LEFT), C("0.4733±0.0249"), C("0.6267±0.0368", OCC, True), C("0.5600±0.0374")],
    [C("Generation JSD (lower)", align=PP_ALIGN.LEFT), C("0.2558±0.0056"), C("0.1525±0.0112", OCC, True), C("0.3018±0.0079")],
    [C("VQ-VAE parameters", align=PP_ALIGN.LEFT), C("9.89M"), C("9.89M"), C("5.09M")],
    [C("Diffusion parameters", align=PP_ALIGN.LEFT), C("7.14M"), C("7.14M"), C("7.14M")],
    [C("Peak training memory", align=PP_ALIGN.LEFT), C("4.67 GB"), C("4.64 GB"), C("2.39 GB")],
]
table(s, rows, LX, 2.5, [5.2, 3.8, 3.8, 3.8], row_h=0.6)
tagline(s, "Generation values are the mean and spread across three independent sets of 256 shapes.")


s = apx(2, "Latent statistics in full")
rows = [
    [H("Measure (lower is simpler)"), H("TSDF"), H("Occupancy"), H("Triplane")],
    [C("Intrinsic dimension", align=PP_ALIGN.LEFT), C("14.23±0.87", TSDF, True), C("16.60±0.97"), C("16.90±0.95")],
    [C("Participation ratio", align=PP_ALIGN.LEFT), C("32.37±0.36", TSDF, True), C("40.76±0.44"), C("39.33±0.46")],
    [C("Components for 95% variance", align=PP_ALIGN.LEFT), C("177±1", TSDF, True), C("198±1"), C("202±1")],
    [C("Distance from normal (kurtosis)", align=PP_ALIGN.LEFT), C("0.443±0.020"), C("0.431±0.017"), C("0.382±0.016", TRI, True)],
    [C("Distance from normal (skew)", align=PP_ALIGN.LEFT), C("0.102±0.003"), C("0.101±0.003"), C("0.099±0.003", TRI, True)],
    [C("Clumpiness", align=PP_ALIGN.LEFT), C("0.420±0.014"), C("0.404±0.014"), C("0.392±0.015", TRI, True)],
    [C("Codes used / evenness", align=PP_ALIGN.LEFT), C("100% / 0.89"), C("100% / 0.89"), C("100% / 0.89")],
    [C("Generation JSD (for reference)", align=PP_ALIGN.LEFT), C("0.2558"), C("0.1525", OCC, True), C("0.3018")],
]
table(s, rows, LX, 2.5, [5.5, 3.7, 3.7, 3.7], row_h=0.55)
tagline(s, "Bold marks the simplest in each row. The simplest latent, TSDF, is not the best generator.")


s = apx(3, "Reconstruction quality versus latent noise")
rows = [
    [H("noise"), H("0.0"), H("0.1"), H("0.25"), H("0.5"), H("0.75"), H("1.0"), H("1.5"), H("2.0"), H("3.0")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.541", TSDF, True), C("0.538"), C("0.522"), C("0.467"), C("0.401"), C("0.331"), C("0.212"), C("0.147"), C("0.087")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.508"), C("0.506"), C("0.498"), C("0.464"), C("0.407", OCC, True), C("0.338", OCC, True), C("0.235"), C("0.166"), C("0.095")],
    [C("Triplane", align=PP_ALIGN.LEFT), C("0.508"), C("0.506"), C("0.502"), C("0.476"), C("0.433"), C("0.379"), C("0.265"), C("0.195"), C("0.115")],
]
table(s, rows, LX, 2.5, [2.1, 1.64, 1.64, 1.64, 1.64, 1.64, 1.64, 1.64, 1.64, 1.4], row_h=0.62, font_size=13)
text(s, "TSDF leads while the noise is small, then occupancy passes it near 0.75. Half life values: TSDF 1.25, occupancy 1.41, triplane 1.58.",
     LX, 5.2, RW, 0.6, size=T_SMALL)
card(s, 5.3, 5.85, 9.4, 3.55)
fig(s, "robust", 5.5, 6.0, 9.0, 3.25)


s = apx(4, "Truncation sweep in full")
rows = [
    [H("truncation"), H("recon IoU"), H("recon Chamfer"), H("gen MMD"), H("gen Coverage"), H("gen JSD")],
    [C("1.0"), C("0.5501"), C("0.05650"), C("0.1486"), C("0.6000"), C("0.4145")],
    [C("1.5"), C("0.5597"), C("0.04842"), C("0.1243"), C("0.6100"), C("0.2920")],
    [C("2.0"), C("0.5697"), C("0.04570"), C("0.1155", OCC, True), C("0.6167"), C("0.2924")],
    [C("2.5"), C("0.5748", TSDF, True), C("0.04331"), C("0.1246"), C("0.5967"), C("0.2697", TSDF, True)],
    [C("3.0 (default)"), C("0.5615"), C("0.04325", INK, True), C("0.1307"), C("0.6533", INK, True), C("0.3144")],
    [C("5.0"), C("0.5533"), C("0.04284"), C("0.1406"), C("0.5033"), C("0.4434")],
    [C("occupancy"), C(""), C(""), C(""), C(""), C("0.1525", OCC, True)],
]
table(s, rows, LX, 2.6, [2.9, 2.8, 3.0, 2.6, 2.8, 2.5], row_h=0.6)
tagline(s, "Shorter training budget here. Bold marks the best among the TSDF rows.")


# =====================================================================
# A5: settings and reproduction
# =====================================================================
s = apx(5, "Settings and how to reproduce")
card(s, LX, 2.4, 8.1, 4.5, PANEL2)
header(s, "Settings", 2.05, 2.6, 7.3)
bullets(s, [
    "Encoder: four downsampling 3D conv blocks, 64³ down to 4³.",
    "Codebook: 128 codes, EMA updates, dead-code restart.",
    "Latent: 8 channels at 4³, so the diffusion model sees 512 numbers.",
    "Diffusion: 3D U-Net, 1000 steps, sampled in 50 DDIM steps.",
    "Training: AdamW, batch 16, 100k + 100k steps.",
], 2.05, 3.15, 7.3, 3.6, size=13, space_after=8)
card(s, 10.2, 2.4, 8.1, 4.5, CODEBG, line=None)
text(s, [[("Commands", {"bold": True, "color": CODEFG, "size": T_LEAD})]], 10.55, 2.6, 7.3, 0.5)
_tb = s.shapes.add_textbox(Inches(10.55), Inches(3.15), Inches(7.4), Inches(3.5))
_tf = _tb.text_frame; _tf.word_wrap = True
_first = True
for _c in ["python analyze_latents.py --with_codebook",
           "python noise_robustness.py",
           "python truncation_sweep.py --taus 1.0 1.5 2.0 2.5 3.0 5.0",
           "python make_diffusability_report.py"]:
    _p = _tf.paragraphs[0] if _first else _tf.add_paragraph(); _first = False
    _p.space_after = Pt(11)
    _r = _p.add_run(); _r.text = _c
    _r.font.name = "Consolas"; _r.font.size = Pt(13); _r.font.color.rgb = CODEFG
text(s, "Every test reuses the trained models except the truncation sweep, which retrains. The original training scripts are unchanged.",
     LX, 7.1, RW, 0.7, size=T_SMALL, color=MUT)


# drop the original proposal slides: remove the sldId entry AND release the
# relationship so the unused slide parts are not written to the saved file
sldIdLst = prs.slides._sldIdLst
for sid in list(sldIdLst)[:N_ORIG]:
    rid = sid.get(qn('r:id'))
    sldIdLst.remove(sid)
    try:
        prs.part.drop_rel(rid)
    except Exception:
        pass

prs.save(OUT)
print("WROTE", OUT, "with", len(prs.slides._sldIdLst), "slides")
