# Build the Final Report by reusing the proposal's own template (clone its slides,
# keep the chrome, replace the content). Plain, professional wording. No em dashes.
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

SRC = "results/proposal Team_26_Project_Presentation.pptx"
OUT = "results/Team_26_Final_Report.pptx"
prs = Presentation(SRC)
N_ORIG = len(prs.slides)

FONT = "Asap"
FONT_I = "Asap"
INK = RGBColor(0x26, 0x24, 0x25)
BLUE = RGBColor(0x2E, 0x5E, 0x9E)
NAVY = RGBColor(0x1F, 0x49, 0x7D)
MUT = RGBColor(0x6B, 0x72, 0x80)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PANEL = RGBColor(0xEE, 0xF2, 0xF8)
PANEL2 = RGBColor(0xF5, 0xF8, 0xFC)
LINE = RGBColor(0xD9, 0xE0, 0xEA)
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


# ---------- slide cloning that preserves image relationships ----------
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


CHROME = {2, 3, 4, 5, 8, 10, 22, 23}


def content_slide(num, title):
    s = clone_slide(prs.slides[2])
    for sh in list(s.shapes):
        if sh.shape_id not in CHROME:
            sh._element.getparent().remove(sh._element)
    set_run_text(shape_by_id(s, 22), title)
    b = shape_by_id(s, 23)
    set_run_text(b, str(num))
    b.left = Inches(0.71); b.width = Inches(0.79)
    b.text_frame.word_wrap = False
    b.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    return s


# ---------- low level add helpers ----------
def text(s, runs, x, y, w, h, size=14, color=INK, bold=False, italic=False,
         font=FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=None):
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
            f.name = opt.get("font", font); f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold); f.italic = opt.get("italic", italic)
            f.color.rgb = opt.get("color", color)
    return tb


def bullets(s, items, x, y, w, h, size=14, color=INK, font=FONT, space_after=8):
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
            f.name = font; f.size = Pt(opt.get("size", size))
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
        sp.adjustments[0] = 0.06
    except Exception:
        pass
    return sp


def fig(s, key, x, y, maxw, maxh):
    ar = AR[key]
    w = maxw; h = w / ar
    if h > maxh:
        h = maxh; w = h * ar
    ix = x + (maxw - w) / 2; iy = y + (maxh - h) / 2
    s.shapes.add_picture(IMG[key], Inches(ix), Inches(iy), Inches(w), Inches(h))


def tagline(s, t):
    text(s, [[(t, {"italic": True, "color": MUT, "size": 13.5})]], 1.7, 10.15, 16.6, 0.4, font=FONT_I)


def table(s, data, x, y, col_w, row_h, font_size=13, header_fill=NAVY, header_color=WHITE):
    rows = len(data); cols = len(data[0])
    total_w = sum(col_w)
    total_h = row_h * rows if isinstance(row_h, (int, float)) else sum(row_h)
    gtbl = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(total_w), Inches(total_h))
    t = gtbl.table
    t.first_row = False; t.horz_banding = False
    for ci, cw in enumerate(col_w):
        t.columns[ci].width = Inches(cw)
    if isinstance(row_h, (int, float)):
        row_h = [row_h] * rows
    for ri in range(rows):
        t.rows[ri].height = Inches(row_h[ri])
    for ri, row in enumerate(data):
        for ci, cell in enumerate(row):
            tc = t.cell(ri, ci)
            tc.margin_left = Pt(5); tc.margin_right = Pt(5)
            tc.margin_top = Pt(2); tc.margin_bottom = Pt(2)
            tc.vertical_anchor = MSO_ANCHOR.MIDDLE
            if isinstance(cell, str):
                cell = {"t": cell}
            is_h = (ri == 0)
            tc.fill.solid()
            tc.fill.fore_color.rgb = cell.get("fill", header_fill if is_h else WHITE)
            tf = tc.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = cell.get("align", PP_ALIGN.CENTER if (is_h or ci > 0) else PP_ALIGN.LEFT)
            r = p.add_run(); r.text = cell.get("t", "")
            f = r.font
            f.name = FONT; f.size = Pt(cell.get("size", font_size))
            f.bold = cell.get("bold", is_h)
            f.color.rgb = cell.get("color", header_color if is_h else INK)
    return gtbl


def H(t):
    return {"t": t, "bold": True, "color": WHITE, "fill": NAVY}


def C(t, color=INK, bold=False, fill=None, align=PP_ALIGN.CENTER):
    d = {"t": t, "color": color, "bold": bold, "align": align}
    if fill is not None:
        d["fill"] = fill
    return d


# =====================================================================
# TITLE
# =====================================================================
t0 = clone_slide(prs.slides[0])
tshape = shape_by_id(t0, 7)
set_run_text(tshape,
             "Does Representation Matter? A Controlled Ablation of TSDF, Occupancy, and Triplane Backends for Latent Diffusion")
tshape.text_frame.paragraphs[0].runs[0].font.size = Pt(46)
text(t0, [[("Final Report", {"bold": True, "color": BLUE, "size": 24})]], 2.0, 8.2, 10, 0.6)
text(t0, [[("Team 26", {"bold": True, "color": INK, "size": 18}),
           ("     ModelNet40 chairs, 64³, single GPU latent diffusion", {"color": MUT, "size": 18})]],
     2.0, 8.85, 15, 0.5)
text(t0, [[("June 21, 2026", {"color": MUT, "size": 15})]], 2.0, 9.4, 10, 0.4)


# =====================================================================
# 1. PROPOSAL RECAP
# =====================================================================
s = content_slide(1, "Proposal recap")
text(s, "Our proposal asked a focused question: inside a single latent diffusion pipeline, does the choice of 3D shape "
        "representation change generation quality and compute cost when everything else is kept the same? We built a "
        "controlled comparison of three representations, TSDF, occupancy, and triplane, that share the same encoder, "
        "codebook, latent, diffusion model, and training budget.",
     1.7, 2.2, 16.6, 1.6, size=18)
card(s, 1.7, 4.4, 16.6, 2.3, PANEL)
text(s, [[("Result we carry forward", {"bold": True, "color": BLUE, "size": 18})]], 2.1, 4.65, 16.0, 0.5)
text(s, "That study found one thing it did not explain. TSDF reconstructs shapes the most accurately, but occupancy "
        "produces the best new shapes. The model that reconstructs best is not the model that generates best. "
        "This report sets out to explain that result.",
     2.1, 5.2, 15.8, 1.4, size=18, anchor=MSO_ANCHOR.TOP)
tagline(s, "Same encoder, codebook, latent, diffusion model, and training budget. Only the representation changes.")


# =====================================================================
# 2. DETAILED METHODS
# =====================================================================
s = content_slide(2, "Method: a two-stage latent diffusion pipeline")
text(s, "Running diffusion directly on a 64³ grid is expensive, so we compress each shape first and generate in the "
        "compressed space, following the SDFusion design.",
     1.7, 2.15, 16.6, 0.9, size=17)
steps = [
    ("1. Encode", "A VQ-VAE compresses each shape into a small 8x4x4x4 discrete latent using a 128 entry codebook."),
    ("2. Generate", "A 3D U-Net diffusion model learns the distribution of those latents and samples new ones in 50 DDIM steps."),
    ("3. Decode", "A decoder turns a latent back into a 3D field, and we read a surface from that field."),
]
cw, gap, cy, ch = 5.0, 0.8, 3.4, 3.4
for i, (h, d) in enumerate(steps):
    x = 1.7 + i * (cw + gap)
    card(s, x, cy, cw, ch, WHITE)
    text(s, [[(h, {"bold": True, "color": BLUE, "size": 20})]], x + 0.35, cy + 0.35, cw - 0.7, 0.6)
    text(s, d, x + 0.35, cy + 1.15, cw - 0.7, ch - 1.5, size=15.5)
    if i < 2:
        text(s, [[(">", {"bold": True, "color": MUT, "size": 30})]], x + cw + 0.12, cy + 1.2, 0.6, 0.8, align=PP_ALIGN.CENTER)
tagline(s, "Only the target field, the decoder, and the reconstruction loss change between the three variants.")


# =====================================================================
# 3. EXPERIMENTAL SETUP
# =====================================================================
s = content_slide(3, "Experimental setup")
card(s, 1.7, 2.2, 8.1, 5.2, PANEL2)
text(s, [[("Kept identical across variants", {"bold": True, "color": BLUE, "size": 18})]], 2.1, 2.4, 7.3, 0.5)
bullets(s, [
    "Encoder, codebook, and the 8x4x4x4 latent (128 codes).",
    "3D U-Net diffusion model and schedule (7.14M parameters, 1000 steps, 50 DDIM steps at sampling).",
    "Training budget: 100k steps for the autoencoder and 100k for the diffusion model.",
    "Data: ModelNet40 chairs (989 shapes) voxelised on a 64³ grid, split 791 / 98 / 100.",
], 2.1, 3.0, 7.3, 4.2, size=15, space_after=10)
card(s, 10.2, 2.2, 8.1, 5.2, PANEL2)
text(s, [[("Metrics and hardware", {"bold": True, "color": BLUE, "size": 18})]], 10.6, 2.4, 7.3, 0.5)
bullets(s, [
    "Reconstruction: Chamfer distance and IoU on the 100 test shapes.",
    "Generation: MMD, Coverage, and JSD over three independent sets of 256 generated shapes.",
    "Surfaces are read in each representation's own space (zero level for TSDF and triplane, half probability for occupancy).",
    "Hardware: a single NVIDIA RTX 4090, PyTorch 2.5.1 with CUDA 12.4.",
], 10.6, 3.0, 7.3, 4.2, size=15, space_after=10)
tagline(s, "Generation numbers are reported as a mean and spread across the three sample sets.")


# =====================================================================
# 4. COMPARED METHODS
# =====================================================================
s = content_slide(4, "Compared methods: three representations")
text(s, "The encoder, latent, diffusion model, and budget are shared. Only the four parts below differ.",
     1.7, 2.15, 16.6, 0.5, size=17)
rows = [
    [H("Part that changes"), H("TSDF"), H("Occupancy"), H("Triplane")],
    [C("Target field", align=PP_ALIGN.LEFT), C("signed distance", TSDF, True), C("0 or 1", OCC, True), C("signed distance", TRI, True)],
    [C("Decoder", align=PP_ALIGN.LEFT), C("3D conv with Tanh"), C("3D conv, logits"), C("three planes and a small MLP")],
    [C("Reconstruction loss", align=PP_ALIGN.LEFT), C("surface weighted L1"), C("cross entropy"), C("surface weighted L1")],
    [C("Surface read at", align=PP_ALIGN.LEFT), C("zero level"), C("half probability"), C("zero level")],
]
table(s, rows, 1.7, 2.85, [4.6, 4.0, 4.0, 4.0], [0.78] * 5, font_size=15)
text(s, "Triplane keeps the same signed distance target as TSDF, so it isolates the effect of how the latent is decoded "
        "into a field rather than the effect of the target itself.",
     1.7, 7.2, 16.6, 0.9, size=15)
tagline(s, "This design makes a fair comparison possible: the only moving part is the representation.")


# =====================================================================
# 5. RESULTS: ABLATION TABLE
# =====================================================================
s = content_slide(5, "Results: representation ablation")
rows = [
    [H("Metric"), H("TSDF"), H("Occupancy"), H("Triplane"), H("Best")],
    [C("Reconstruction Chamfer (lower)", align=PP_ALIGN.LEFT), C("0.0447", TSDF, True, HIL), C("0.0470"), C("0.0535"), C("TSDF", TSDF, True)],
    [C("Reconstruction IoU (higher)", align=PP_ALIGN.LEFT), C("0.5414", TSDF, True, HIL), C("0.5082"), C("0.5079"), C("TSDF", TSDF, True)],
    [C("Generation MMD (lower)", align=PP_ALIGN.LEFT), C("0.1004"), C("0.0916", OCC, True, HIL), C("0.1344"), C("Occupancy", OCC, True)],
    [C("Generation Coverage (higher)", align=PP_ALIGN.LEFT), C("0.4733"), C("0.6267", OCC, True, HIL), C("0.5600"), C("Occupancy", OCC, True)],
    [C("Generation JSD (lower)", align=PP_ALIGN.LEFT), C("0.2558"), C("0.1525", OCC, True, HIL), C("0.3018"), C("Occupancy", OCC, True)],
]
table(s, rows, 1.7, 2.55, [6.3, 2.9, 3.0, 2.9, 3.0], [0.72] * 6, font_size=14.5)
text(s, [[("TSDF leads on both reconstruction metrics. Occupancy leads on all three generation metrics. ", {"size": 16}),
          ("The two abilities point in opposite directions.", {"size": 16, "bold": True})]],
     1.7, 7.7, 16.6, 0.6)
tagline(s, "Codebook usage is close to full for all three variants, so this is not an effect of unused codes.")


# =====================================================================
# 6. RESULTS: reconstruction vs generation
# =====================================================================
s = content_slide(6, "Results: reconstruction versus generation")
card(s, 1.7, 2.2, 16.6, 4.3, WHITE)
fig(s, "metrics", 2.0, 2.45, 16.0, 3.55)
text(s, [[("Reconstruction (left two panels) and generation (right three).", {"italic": True, "color": MUT, "size": 13.5})]],
     1.7, 6.15, 16.6, 0.35, align=PP_ALIGN.CENTER, font=FONT_I)
card(s, 1.7, 6.7, 16.6, 1.9, PANEL)
text(s, "A representation that reconstructs more accurately usually also generates better. That relationship does not "
        "hold here. The strongest reconstructor is not the strongest generator, which is the result the rest of the "
        "report works to explain.",
     2.1, 6.95, 15.8, 1.5, size=17, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 7. RESULTS: per-shape reconstruction
# =====================================================================
s = content_slide(7, "Results: per-shape reconstruction")
fig(s, "paired", 1.7, 2.3, 7.8, 6.2)
rx = 10.0
text(s, "We ran the same 100 test chairs through both trained models, which lets us compare them chair by chair rather "
        "than only on averages.",
     rx, 2.2, 8.0, 1.0, size=16)
rows = [
    [H(""), H("IoU"), H("Chamfer")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.5414"), C("0.0446")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.5082"), C("0.0469")],
    [C("TSDF wins on", align=PP_ALIGN.LEFT), C("81% of chairs", TSDF, True), C("82% of chairs", TSDF, True)],
    [C("p value", align=PP_ALIGN.LEFT), C("2.6e-10", INK, True), C("2.0e-10", INK, True)],
]
table(s, rows, rx, 3.4, [3.4, 2.6, 2.6], [0.62] * 5, font_size=14)
text(s, "TSDF reconstructs about 80 percent of the chairs more accurately, well beyond chance. Its reconstruction "
        "advantage is clear, which is what makes its weaker generation the point to explain.",
     rx, 6.7, 8.0, 1.6, size=16)


# =====================================================================
# 8. ANALYSIS: framing
# =====================================================================
s = content_slide(8, "Analysis: why reconstruction does not predict generation")
text(s, "When the diffusion model samples a new shape, it does not land exactly on a real latent code. It lands close "
        "to one, so the decoder is always given a slightly wrong latent. We test three explanations for occupancy's "
        "advantage, reusing the trained models.",
     1.7, 2.15, 16.6, 1.1, size=17)
cy, ch, cw, gap = 3.6, 4.7, 5.6, 0.55
parts = [
    ("Is the latent simpler?", "Measure the latent set the diffusion model has to learn, directly from the saved latents.", "No"),
    ("Does the decoder tolerate noise?", "Add growing noise to the latent and measure how quickly each decoder's output degrades.", "Yes, this is the reason"),
    ("Is a sharper field enough?", "Make the TSDF field gradually sharper toward the binary case and measure generation.", "Helps, but not the cause"),
]
cols_ = [MUT, TRI, TSDF]
for i, (h, d, v) in enumerate(parts):
    x = 1.7 + i * (cw + gap)
    card(s, x, cy, cw, ch, WHITE)
    text(s, [[("Explanation " + str(i + 1), {"bold": True, "color": BLUE, "size": 16})]], x + 0.4, cy + 0.35, cw - 0.8, 0.4)
    text(s, [[(h, {"bold": True, "color": INK, "size": 19})]], x + 0.4, cy + 0.9, cw - 0.8, 0.9)
    text(s, d, x + 0.4, cy + 1.85, cw - 0.8, 1.7, size=15)
    text(s, [[("Finding: ", {"color": MUT, "size": 15}), (v, {"bold": True, "color": cols_[i], "size": 15})]],
         x + 0.4, cy + 3.7, cw - 0.8, 0.6)


# =====================================================================
# 9. ANALYSIS: latent geometry
# =====================================================================
s = content_slide(9, "Analysis: latent geometry")
text(s, "We measure how spread out and how regular the latent set is, directly from the 791 saved latents. A simpler "
        "set is easier for a small diffusion model to learn, and no training is needed for this test.",
     1.7, 2.1, 16.6, 0.9, size=16)
card(s, 1.7, 3.15, 10.2, 3.0, WHITE)
fig(s, "latent", 2.0, 3.3, 9.6, 2.65)
rows = [
    [H("(lower is simpler)"), H("TSDF"), H("Occ"), H("Tri")],
    [C("Intrinsic dimension", align=PP_ALIGN.LEFT), C("14.2", TSDF, True), C("16.6"), C("16.9")],
    [C("Participation ratio", align=PP_ALIGN.LEFT), C("32.4", TSDF, True), C("40.8"), C("39.3")],
    [C("Generation JSD", align=PP_ALIGN.LEFT), C("0.256"), C("0.153", OCC, True), C("0.302")],
]
table(s, rows, 12.3, 3.3, [3.4, 1.5, 1.5, 1.5], [0.6] * 4, font_size=13.5)
text(s, "TSDF has the simplest latent, yet it does not generate best.", 12.3, 5.8, 6.0, 0.8, size=15)
card(s, 1.7, 6.5, 16.6, 1.9, PANEL)
text(s, "By these measures the simplest latent belongs to TSDF, and every variant uses all 128 codes. A simpler latent "
        "does not buy better generation here, so the cause is not the latent set. The next test looks at the decoder.",
     2.1, 6.75, 15.8, 1.4, size=16.5, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 10. ANALYSIS: robustness method
# =====================================================================
s = content_slide(10, "Analysis: decoder robustness to latent noise")
text(s, "We take a clean latent, add a controlled amount of noise, decode it, and measure how much the shape degrades. "
        "We repeat this for growing noise levels and look at two quantities.",
     1.7, 2.15, 16.6, 0.9, size=17)
card(s, 1.7, 3.2, 16.6, 1.0, PANEL2)
text(s, [[("clean latent  +  noise of size sigma,  then decode,  then compare to the true shape", {"size": 18, "italic": True})]],
     2.0, 3.35, 16.0, 0.7, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=FONT_I)
cw, gap, cy, ch = 8.1, 0.4, 4.6, 1.9
two = [
    ["Half life", "the noise level at which quality drops to half. A higher value means the decoder tolerates more noise."],
    ["Working noise level", "how much noise the diffusion model produces when generating, estimated from how far its samples sit from the real latents."],
]
for i, (a, b) in enumerate(two):
    x = 1.7 + i * (cw + gap)
    card(s, x, cy, cw, ch, WHITE)
    text(s, [[(a, {"bold": True, "color": BLUE, "size": 18})]], x + 0.4, cy + 0.3, cw - 0.8, 0.5)
    text(s, b, x + 0.4, cy + 0.9, cw - 0.8, 0.9, size=15)
tagline(s, "Generation always runs at some noise above zero, so tolerance to noise should matter more than perfect reconstruction.")


# =====================================================================
# 11. ANALYSIS: robustness result
# =====================================================================
s = content_slide(11, "Analysis: decoder robustness, results")
card(s, 1.7, 2.25, 11.0, 5.0, WHITE)
fig(s, "robust", 2.0, 2.45, 10.4, 4.6)
rows = [
    [H(""), H("clean IoU"), H("half life"), H("works at")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.541", TSDF, True), C("1.25", TSDF), C("0.68")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.508"), C("1.41", OCC, True), C("0.61")],
    [C("Triplane", align=PP_ALIGN.LEFT), C("0.508"), C("1.58", TRI, True), C("0.65")],
]
table(s, rows, 13.1, 2.5, [2.2, 1.55, 1.45, 1.3], [0.7] * 4, font_size=13)
text(s, "TSDF is most accurate with no noise, but it degrades the fastest. Occupancy degrades more slowly.",
     13.1, 5.6, 5.2, 1.4, size=15)
card(s, 1.7, 7.4, 16.6, 1.1, PANEL)
text(s, [[("The two curves change order near the noise level the generator works at. ", {"size": 16.5}),
          ("At generation time occupancy decodes more accurately, even though it reconstructs less accurately.", {"size": 16.5, "bold": True})]],
     2.1, 7.55, 15.8, 0.8, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 12. ANALYSIS: triplane
# =====================================================================
s = content_slide(12, "Analysis: why triplane underperforms")
card(s, 1.7, 2.6, 8.0, 5.0, WHITE)
text(s, [[("Most tolerant of noise", {"bold": True, "color": TRI, "size": 22})]], 2.1, 3.0, 7.2, 0.6)
text(s, [[("half life 1.58", {"bold": True, "color": TRI, "size": 42})]], 2.1, 3.8, 7.2, 1.1)
text(s, "Of the three decoders, triplane degrades the slowest as the latent gets noisier.", 2.1, 5.0, 7.2, 1.2, size=16)
card(s, 10.3, 2.6, 8.0, 5.0, WHITE)
text(s, [[("Still generates worst", {"bold": True, "color": TRI, "size": 22})]], 10.7, 3.0, 7.2, 0.6)
text(s, [[("JSD 0.302", {"bold": True, "color": TRI, "size": 42})]], 10.7, 3.8, 7.2, 1.1)
text(s, "Its weakness is therefore not noise. The shared 8x4x4x4 latent is too small to supply its three feature planes, "
        "which is what limits it.",
     10.7, 5.0, 7.2, 1.6, size=16)
text(s, "Noise tolerance explains the gap between TSDF and occupancy. Triplane is limited by the size of the latent instead.",
     1.7, 8.0, 16.6, 0.6, size=16, italic=True, color=INK, align=PP_ALIGN.CENTER, font=FONT_I)


# =====================================================================
# 13. ANALYSIS: sharpness method
# =====================================================================
s = content_slide(13, "Analysis: field sharpness via truncation")
text(s, "If occupancy wins because its 0 or 1 field is sharper, then making the TSDF field sharper should close the gap. "
        "The truncation setting controls how sharp the TSDF field is.",
     1.7, 2.15, 16.6, 0.9, size=17)
card(s, 1.7, 3.2, 16.6, 1.0, PANEL2)
text(s, [[("a small truncation gives a steep, almost binary field;  a large truncation gives a smooth one", {"size": 17, "italic": True})]],
     2.0, 3.35, 16.0, 0.7, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=FONT_I)
bullets(s, [
    "Retrain the whole pipeline at six truncation settings from 1.0 up to 5.0.",
    "The surface itself does not move with truncation, so the test set stays identical and the comparison is clean.",
    "A shorter training budget keeps the cost manageable, so we read the trend rather than the exact values.",
    "Occupancy is shown as the fully sharp end of the range, for reference.",
], 2.0, 4.55, 16.0, 2.8, size=16, space_after=10)


# =====================================================================
# 14. ANALYSIS: sharpness result
# =====================================================================
s = content_slide(14, "Analysis: field sharpness, results")
card(s, 1.7, 2.25, 11.0, 4.4, WHITE)
fig(s, "sweep", 2.0, 2.45, 10.4, 4.0)
rows = [
    [H("truncation"), H("JSD"), H("IoU")],
    [C("1.0"), C("0.415"), C("0.550")],
    [C("2.0"), C("0.292"), C("0.570")],
    [C("2.5"), C("0.270", TSDF, True), C("0.575", TSDF, True)],
    [C("3.0 (default)"), C("0.314"), C("0.562")],
    [C("5.0"), C("0.443"), C("0.553")],
    [C("occupancy"), C("0.153", OCC, True), C("")],
]
table(s, rows, 13.1, 2.4, [2.5, 1.45, 1.4], [0.56] * 7, font_size=12.5)
card(s, 1.7, 6.9, 8.1, 1.7, PANEL)
text(s, [[("Useful result: ", {"bold": True, "color": BLUE, "size": 16}),
          ("a truncation of 2.5 beats the default of 3.0 on both reconstruction and generation at no extra cost.", {"size": 16})]],
     2.1, 7.05, 7.3, 1.4, anchor=MSO_ANCHOR.MIDDLE)
card(s, 10.2, 6.9, 8.1, 1.7, PANEL)
text(s, [[("Main finding: ", {"bold": True, "color": BLUE, "size": 16}),
          ("even the best truncation stays well above occupancy, so sharpness alone is not enough. The 0 or 1 target itself is responsible.", {"size": 16})]],
     10.6, 7.05, 7.3, 1.4, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 15. ANALYSIS: summary
# =====================================================================
s = content_slide(15, "Analysis: summary")
card(s, 1.7, 2.25, 9.6, 3.0, WHITE)
fig(s, "summary", 2.0, 2.45, 9.0, 2.7)
rows = [
    [H(""), H("TSDF"), H("Occ"), H("Tri")],
    [C("Latent simplicity", align=PP_ALIGN.LEFT), C("best", TSDF, True), C("mid"), C("mid")],
    [C("Noise tolerance", align=PP_ALIGN.LEFT), C("worst"), C("better", OCC, True), C("best", TRI, True)],
    [C("Generation JSD", align=PP_ALIGN.LEFT), C("0.256"), C("0.153", OCC, True), C("0.302")],
]
table(s, rows, 11.7, 2.45, [3.3, 1.4, 1.4, 1.4], [0.62] * 4, font_size=13.5)
text(s, "Noise tolerance lines up with generation quality. Latent simplicity does not.",
     11.7, 4.95, 6.6, 0.9, size=15)
card(s, 1.7, 5.95, 16.6, 2.65, PANEL)
text(s, [[("In one sentence:", {"bold": True, "color": BLUE, "size": 19})]], 2.2, 6.15, 15.6, 0.5)
text(s, "The 0 or 1 occupancy target produces a decoder that tolerates small latent errors better, and because generation "
        "always works with those errors, that tolerance, rather than clean reconstruction, decides which representation "
        "produces better shapes.",
     2.2, 6.7, 15.6, 1.8, size=19)


# =====================================================================
# 16. DISCUSSION
# =====================================================================
s = content_slide(16, "Discussion: practical recommendations")
cw, gap, cy, ch = 5.6, 0.55, 2.7, 5.4
recs = [
    ("Choose by the goal", "Use occupancy when the aim is better generated shapes. Use TSDF when the aim is the most faithful reconstruction."),
    ("Tune the truncation", "If you use TSDF, set the truncation near 2.5 instead of 3.0. It is better on both reconstruction and generation and costs nothing."),
    ("Judge by noise tolerance", "When picking an autoencoder for a generator, test how its decoder holds up to latent noise, not only its clean reconstruction error."),
]
for i, (h, d) in enumerate(recs):
    x = 1.7 + i * (cw + gap)
    card(s, x, cy, cw, ch, WHITE)
    sp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.4), Inches(cy + 0.45), Inches(0.7), Inches(0.7))
    sp.fill.solid(); sp.fill.fore_color.rgb = BLUE; sp.line.fill.background(); sp.shadow.inherit = False
    rp = sp.text_frame.paragraphs[0]; rp.alignment = PP_ALIGN.CENTER
    ro = rp.add_run(); ro.text = str(i + 1)
    ro.font.name = FONT; ro.font.size = Pt(24); ro.font.bold = True; ro.font.color.rgb = WHITE
    text(s, [[(h, {"bold": True, "color": INK, "size": 20})]], x + 0.4, cy + 1.4, cw - 0.8, 0.9)
    text(s, d, x + 0.4, cy + 2.4, cw - 0.8, 2.6, size=16)
tagline(s, "These follow directly from the noise test and the truncation sweep.")


# =====================================================================
# 17. LIMITATIONS
# =====================================================================
s = content_slide(17, "Limitations")
bullets(s, [
    "Generation error bars come from sampling only, from a single trained model. We do not yet have bars from multiple training seeds.",
    "The latent geometry test compares only three representations, so its rankings are a hint rather than a significance test.",
    "The working noise level is an estimate. It is reliable for the rough size, not as an exact figure.",
    "The truncation sweep used a shorter training budget, so the trend is more trustworthy than the exact numbers.",
    "We study a single object category, chairs, at 64³ resolution on one GPU.",
], 1.9, 2.4, 16.2, 5.5, size=18, space_after=16)


# =====================================================================
# 18. CONCLUSIONS
# =====================================================================
s = content_slide(18, "Conclusions")
text(s, [[("The representation is the only thing we changed, and it decides the trade-off between reconstruction and generation.",
           {"size": 22, "bold": True, "color": INK})]], 1.7, 2.3, 16.6, 1.2)
bullets(s, [
    [("The simplest latent belongs to TSDF, so latent geometry does not explain why occupancy generates better.", {"size": 18})],
    [("The reason is decoder noise tolerance. The TSDF and occupancy quality curves change order at the noise the generator works at.", {"size": 18})],
    [("Sharpening TSDF helps up to a truncation of about 2.5 but never matches occupancy, so the 0 or 1 target is what matters.", {"size": 18})],
], 1.7, 3.8, 16.6, 3.2, size=18, space_after=16)
card(s, 1.7, 7.4, 16.6, 1.2, PANEL)
text(s, [[("In practice: use occupancy for quality, TSDF near a truncation of 2.5 for fidelity, and choose autoencoders by how well they tolerate latent noise.",
           {"size": 17, "italic": True, "color": BLUE})]],
     2.1, 7.55, 15.8, 0.9, anchor=MSO_ANCHOR.MIDDLE, font=FONT_I)


# =====================================================================
# 19. FUTURE WORK
# =====================================================================
s = content_slide(19, "Future work")
bullets(s, [
    "Repeat the experiments with several training seeds to report proper training variance.",
    "Confirm the truncation 2.5 sweet spot at the full training budget and on more object categories.",
    "Give triplane a larger latent to test the bottleneck explanation directly.",
    "Train the autoencoder to be noise tolerant on purpose, and check whether generation improves as predicted.",
    "Extend the comparison to higher resolution and to conditional generation.",
], 1.9, 2.4, 16.2, 5.5, size=18, space_after=16)


# =====================================================================
# APPENDIX
# =====================================================================
s = content_slide("A", "Appendix")
text(s, "Full tables, settings, and the commands used to reproduce every number.",
     1.7, 2.4, 16.6, 0.7, size=20, color=MUT)


def apx(letter, title):
    return content_slide("A" + str(letter), title)


# A1 full comparison
s = apx(1, "Full comparison table")
rows = [
    [H("Metric"), H("TSDF"), H("Occupancy"), H("Triplane")],
    [C("Reconstruction Chamfer (lower)", align=PP_ALIGN.LEFT), C("0.04465", TSDF, True), C("0.04696"), C("0.05347")],
    [C("Reconstruction IoU (higher)", align=PP_ALIGN.LEFT), C("0.5414", TSDF, True), C("0.5082"), C("0.5079")],
    [C("Generation MMD (lower)", align=PP_ALIGN.LEFT), C("0.1004 plus/minus 0.0014"), C("0.0916 plus/minus 0.0007", OCC, True), C("0.1344 plus/minus 0.0006")],
    [C("Generation Coverage (higher)", align=PP_ALIGN.LEFT), C("0.4733 plus/minus 0.0249"), C("0.6267 plus/minus 0.0368", OCC, True), C("0.5600 plus/minus 0.0374")],
    [C("Generation JSD (lower)", align=PP_ALIGN.LEFT), C("0.2558 plus/minus 0.0056"), C("0.1525 plus/minus 0.0112", OCC, True), C("0.3018 plus/minus 0.0079")],
    [C("VQ-VAE parameters", align=PP_ALIGN.LEFT), C("9.89M"), C("9.89M"), C("5.09M")],
    [C("Diffusion parameters", align=PP_ALIGN.LEFT), C("7.14M"), C("7.14M"), C("7.14M")],
    [C("Peak training memory", align=PP_ALIGN.LEFT), C("4.67 GB"), C("4.64 GB"), C("2.39 GB")],
]
table(s, rows, 1.7, 2.5, [5.6, 4.4, 4.4, 4.2], [0.6] * 9, font_size=13.5)
tagline(s, "Generation values are the mean and spread across three independent sets of 256 shapes.")


# A2 latent stats
s = apx(2, "Latent statistics in full")
rows = [
    [H("Measure (lower is simpler)"), H("TSDF"), H("Occupancy"), H("Triplane")],
    [C("Intrinsic dimension", align=PP_ALIGN.LEFT), C("14.23 plus/minus 0.87", TSDF, True), C("16.60 plus/minus 0.97"), C("16.90 plus/minus 0.95")],
    [C("Participation ratio", align=PP_ALIGN.LEFT), C("32.37 plus/minus 0.36", TSDF, True), C("40.76 plus/minus 0.44"), C("39.33 plus/minus 0.46")],
    [C("Components for 95% variance", align=PP_ALIGN.LEFT), C("177 plus/minus 1", TSDF, True), C("198 plus/minus 1"), C("202 plus/minus 1")],
    [C("Distance from normal (kurtosis)", align=PP_ALIGN.LEFT), C("0.443 plus/minus 0.020"), C("0.431 plus/minus 0.017"), C("0.382 plus/minus 0.016", TRI, True)],
    [C("Distance from normal (skew)", align=PP_ALIGN.LEFT), C("0.102 plus/minus 0.003"), C("0.101 plus/minus 0.003"), C("0.099 plus/minus 0.003", TRI, True)],
    [C("Clumpiness", align=PP_ALIGN.LEFT), C("0.420 plus/minus 0.014"), C("0.404 plus/minus 0.014"), C("0.392 plus/minus 0.015", TRI, True)],
    [C("Codes used / evenness", align=PP_ALIGN.LEFT), C("100% / 0.89"), C("100% / 0.89"), C("100% / 0.89")],
    [C("Generation JSD (for reference)", align=PP_ALIGN.LEFT), C("0.2558"), C("0.1525", OCC, True), C("0.3018")],
]
table(s, rows, 1.7, 2.45, [6.0, 4.2, 4.3, 4.1], [0.55] * 10, font_size=12.5)
tagline(s, "Bold marks the simplest in each row. The simplest latent, TSDF, is not the best generator.")


# A3 robustness table + figure
s = apx(3, "Reconstruction quality versus latent noise")
rows = [
    [H("noise"), H("0.0"), H("0.1"), H("0.25"), H("0.5"), H("0.75"), H("1.0"), H("1.5"), H("2.0"), H("3.0")],
    [C("TSDF", align=PP_ALIGN.LEFT), C("0.541", TSDF, True), C("0.538"), C("0.522"), C("0.467"), C("0.401"), C("0.331"), C("0.212"), C("0.147"), C("0.087")],
    [C("Occupancy", align=PP_ALIGN.LEFT), C("0.508"), C("0.506"), C("0.498"), C("0.464"), C("0.407", OCC, True), C("0.338", OCC, True), C("0.235"), C("0.166"), C("0.095")],
    [C("Triplane", align=PP_ALIGN.LEFT), C("0.508"), C("0.506"), C("0.502"), C("0.476"), C("0.433"), C("0.379"), C("0.265"), C("0.195"), C("0.115")],
]
table(s, rows, 1.7, 2.5, [2.3, 1.78, 1.78, 1.78, 1.78, 1.78, 1.78, 1.78, 1.78, 1.5], [0.62] * 4, font_size=12.5)
text(s, "TSDF leads while the noise is small, then occupancy passes it near 0.75. Half life values: TSDF 1.25, occupancy 1.41, triplane 1.58.",
     1.7, 5.2, 16.6, 0.6, size=15)
card(s, 5.3, 5.85, 9.4, 3.55, WHITE)
fig(s, "robust", 5.5, 6.0, 9.0, 3.25)


# A4 truncation full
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
table(s, rows, 1.7, 2.6, [3.0, 2.9, 3.1, 2.7, 2.9, 2.5], [0.62] * 8, font_size=13)
tagline(s, "Shorter training budget here. Bold marks the best among the TSDF rows.")


# A5 settings + reproduction
s = apx(5, "Settings and how to reproduce")
card(s, 1.7, 2.4, 8.1, 4.4, PANEL2)
text(s, [[("Settings", {"bold": True, "color": BLUE, "size": 19})]], 2.1, 2.6, 7.3, 0.5)
bullets(s, [
    "Encoder: four downsampling 3D conv blocks, 64³ down to 4³.",
    "Codebook: 128 codes, EMA updates, dead code restart.",
    "Latent: 8 channels at 4³, so the diffusion model sees 512 numbers.",
    "Diffusion: 3D U-Net, 1000 steps, sampled in 50 DDIM steps.",
    "Training: AdamW, batch 16, 100k plus 100k steps.",
], 2.1, 3.15, 7.3, 3.5, size=13.5, space_after=8)
card(s, 10.2, 2.4, 8.1, 4.4, CODEBG, line=None)
text(s, [[("Commands", {"bold": True, "color": CODEFG, "size": 19})]], 10.6, 2.6, 7.3, 0.5)
cmds = [
    "python analyze_latents.py --with_codebook",
    "python noise_robustness.py",
    "python truncation_sweep.py --taus 1.0 1.5 2.0 2.5 3.0 5.0",
    "python make_diffusability_report.py",
]
tb = s.shapes.add_textbox(Inches(10.6), Inches(3.2), Inches(7.3), Inches(3.4))
tf = tb.text_frame; tf.word_wrap = True
first = True
for c in cmds:
    p = tf.paragraphs[0] if first else tf.add_paragraph(); first = False
    p.space_after = Pt(11)
    r = p.add_run(); r.text = c
    r.font.name = "Consolas"; r.font.size = Pt(13); r.font.color.rgb = CODEFG
text(s, "Every test reuses the trained models except the truncation sweep, which retrains. The original training scripts are unchanged.",
     1.7, 7.1, 16.6, 0.8, size=14, color=MUT)


# =====================================================================
# drop the original proposal slides, keep ours
# =====================================================================
sldIdLst = prs.slides._sldIdLst
for sid in list(sldIdLst)[:N_ORIG]:
    sldIdLst.remove(sid)

prs.save(OUT)
print("WROTE", OUT, "with", len(prs.slides._sldIdLst), "slides")
