// Builds talk/bkt_vae_talk.pptx from talk/speaker_notes.md (speaker notes) and the
// cropped figures in talk/slide_figures/.  Every number on a slide is copied
// from docs/results_summary.md or docs/stage_6.md; the source line at the
// bottom of each slide says which section.
//
//   node talk/build_deck.js <inputs.json> <out.pptx>
// inputs.json = { notes: {slideNumber: text}, dims: {figure.png: [w, h]} }
// (written by talk/extract_inputs.py). Backup slides use keys B1..B6.

const path = require("path");
const fs = require("fs");
const pptxgen = require(process.env.PPTXGENJS || "pptxgenjs");

const [, , inputsPath, outPath] = process.argv;
const { notes, dims } = JSON.parse(fs.readFileSync(inputsPath, "utf8"));
const FIG = path.join(__dirname, "slide_figures");

// ---------------------------------------------------------------- palette
// White page, near-black type, one brick-red accent for the numbers that
// matter, greys for everything else. No tinted boxes.
const C = {
  bg: "FFFFFF", ink: "161616", muted: "6E6E6E", accent: "B03A2E",
  green: "4A4A4A", tint: "F3F1EE", rule: "D4D4D4", dark: "161616", onDark: "FFFFFF",
};
const HEAD = "IBM Plex Sans";
const BODY = "IBM Plex Sans";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "Derek Nester";
pres.title = "Does beta-VAE compression keep the vortices of the BKT transition?";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

// WashU shield in the top-right corner of every slide (on both layouts).
// washu_shield.png is 448 x 512 px; keep that aspect ratio.
const SHIELD = { image: { path: path.join(FIG, "washu_shield.png"), x: 9.2, y: 0.3, w: 0.36, h: 0.41 } };
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.bg }, objects: [SHIELD],
  slideNumber: { x: 9.2, y: 5.25, w: 0.5, h: 0.25, fontFace: BODY, fontSize: 10, color: C.muted, align: "right" },
});
pres.defineSlideMaster({ title: "PLAIN", background: { color: C.bg }, objects: [{ image: { ...SHIELD.image } }] });

// ---------------------------------------------------------------- helpers
// The title box stops short of the WashU shield in the top-right corner; the
// few titles too long for one line at 25pt pass size 23 instead of wrapping.
function title(slide, text, size = 25) {
  slide.addText(text, {
    x: 0.5, y: 0.32, w: 8.45, h: 0.85, fontFace: HEAD, fontSize: size, bold: true,
    color: C.ink, valign: "top", margin: 0, isTextBox: true, objectName: "title",
  });
}
function source(slide, text) {
  slide.addText(text, {
    x: 0.5, y: 5.22, w: 8.5, h: 0.28, fontFace: BODY, fontSize: 10, color: C.muted,
    margin: 0, valign: "middle", isTextBox: true, objectName: "source",
  });
}
// Place an image inside a box at its own aspect ratio (never stretched).
function image(slide, file, box, align = "center") {
  const [w0, h0] = dims[file];
  const r = w0 / h0;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = h * r; }
  const x = align === "left" ? box.x : box.x + (box.w - w) / 2;
  const y = box.y + (box.h - h) / 2;
  slide.addImage({ path: path.join(FIG, file), x, y, w, h, objectName: file });
  return { x, y, w, h };
}
// Bulleted text: items are strings or [{text, options}] run arrays.
function bullets(slide, items, box, size = 16) {
  const runs = [];
  items.forEach((item, i) => {
    const last = i === items.length - 1;
    const parts = typeof item === "string" ? [{ text: item }] : item;
    parts.forEach((p, j) => {
      runs.push({
        text: p.text,
        options: {
          // No bullet glyphs: Google's conversion drops them on paragraphs that
          // mix a bold lead-in with plain text, so every list uses spacing instead.
          bold: !!p.bold, color: p.color || C.ink,
          breakLine: j === parts.length - 1 && !last,
          paraSpaceAfter: 10,
        },
      });
    });
  });
  slide.addText(runs, {
    ...box, fontFace: BODY, fontSize: size, color: C.ink, valign: "top",
    margin: 0, isTextBox: true,
  });
}
// A labelled column: small accent label over plain text. No box, no edge
// stripe; whitespace separates columns. (fill is kept for old call sites, ignored.)
function card(slide, box, heading, lines, size = 14, fill = null) {
  const runs = [{ text: heading.toUpperCase(), options: { bold: true, fontSize: 11, color: C.accent, charSpacing: 1, breakLine: true, paraSpaceAfter: 8 } }];
  lines.forEach((l, i) => {
    const parts = typeof l === "string" ? [{ text: l }] : l;
    parts.forEach((p, j) => runs.push({
      text: p.text,
      options: { bold: !!p.bold, fontSize: size, color: C.ink,
        breakLine: j === parts.length - 1 && i < lines.length - 1, paraSpaceAfter: 8 },
    }));
  });
  slide.addText(runs, {
    x: box.x, y: box.y + 0.02, w: box.w - 0.15, h: box.h - 0.04,
    fontFace: BODY, valign: "top", margin: 0, isTextBox: true,
  });
}
function stat(slide, box, big, label, color = C.accent) {
  slide.addText([
    { text: big, options: { fontFace: HEAD, fontSize: 36, bold: true, color, breakLine: true } },
    { text: label, options: { fontFace: BODY, fontSize: 13, color: C.muted } },
  ], { ...box, valign: "top", margin: 0, isTextBox: true });
}
// Light table: bold header, no fill, rule lines between rows only, first column bold.
function table(slide, rows, box, { numCols = [], highlightCol = -1, fontSize = 14 } = {}) {
  const data = rows.map((row, r) => row.map((cell, c) => ({
    text: String(cell),
    options: {
      bold: r === 0 || c === 0, fontFace: BODY, fontSize, color: C.ink,
      align: numCols.includes(c) ? "right" : "left", valign: "middle",
      fill: { color: c === highlightCol && r > 0 ? C.tint : C.bg },
      border: [
        { type: "none" }, { type: "none" },
        { pt: r === 0 ? 1.25 : 0.75, color: r === 0 ? C.muted : C.rule }, { type: "none" },
      ],
      margin: [2, 6, 2, 6],
    },
  })));
  slide.addTable(data, { ...box, rowH: box.rowH || 0.32, autoPage: false });
}
function content(n) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  if (notes[n]) s.addNotes(notes[n]);
  return s;
}

// ================================================================ slides
// 1. Title
{
  const s = pres.addSlide({ masterName: "PLAIN" });
  s.addText("Does β-VAE compression keep the vortices of the BKT transition?", {
    x: 0.5, y: 1.25, w: 5.2, h: 1.9, fontFace: HEAD, fontSize: 30, bold: true,
    color: C.ink, valign: "top", margin: 0, isTextBox: true,
  });
  s.addText("The 2D XY model, a β-VAE, and two baselines: PCA and a plain autoencoder", {
    x: 0.5, y: 3.2, w: 5.0, h: 0.7, fontFace: BODY, fontSize: 15, color: C.muted,
    valign: "top", margin: 0, isTextBox: true,
  });
  s.addText([
    { text: "Derek Nester", options: { bold: true, color: C.ink, breakLine: true } },
    { text: "Physics 4080, Washington University in St. Louis", options: { color: C.muted, breakLine: true } },
    { text: "December 3, 2026", options: { color: C.muted } },
  ], { x: 0.5, y: 4.2, w: 5.2, h: 0.85, fontFace: BODY, fontSize: 13, valign: "top", margin: 0, isTextBox: true });
  image(s, "s01_lattice.png", { x: 6.0, y: 0.75, w: 3.6, h: 3.6 });
  s.addText("L = 32 at T = 1.05: vortices (red) and antivortices (blue)", {
    x: 6.0, y: 4.45, w: 3.6, h: 0.3, fontFace: BODY, fontSize: 10, color: C.muted, align: "center", margin: 0, isTextBox: true,
  });
  s.addNotes(notes[1]);
}

// 2. BKT
{
  const s = content(2);
  title(s, "BKT has no local order parameter; vortices drive it");
  // Animated GIF (talk/make_animation.py): one lattice heated through T_BKT.
  image(s, "s02_heating.gif", { x: 0.5, y: 1.05, w: 4.2, h: 4.1 }, "left");
  bullets(s, [
    [{ text: "H = −J Σ cos(θ_i − θ_j)", bold: true }, { text: " on an L × L periodic lattice of planar spins" }],
    [{ text: "Mermin–Wagner: ", bold: true }, { text: "a continuous symmetry cannot break in 2D at T > 0, so |m| → 0 as L → ∞" }],
    [{ text: "Still a transition at T_BKT: ", bold: true }, { text: "below it vortex–antivortex pairs are bound; above it they unbind" }],
    [{ text: "Vortex: ", bold: true }, { text: "the spins wind once around a plaquette, w = ±1;  ρᵥ = (1/N) Σ |w|" }],
  ], { x: 5.0, y: 1.3, w: 4.5, h: 3.8 }, 15);
  source(s, "Red circles: vortices; blue squares: antivortices. L = 32, Metropolis heating from T = 0.6 to 1.4 (illustration).");
}

// 3. Prior work and the |m| trap
{
  const s = content(3);
  title(s, "On small lattices, |m| is the biggest signal");
  bullets(s, [
    [{ text: "Hu, Singh & Scalettar (PRE 2017): ", bold: true }, { text: "PCA on XY spins (L = 30) finds the magnetization circle; it does not recognize vortices" }],
    [{ text: "Beach, Golubeva & Melko (PRB 2018): ", bold: true }, { text: "a CNN on raw angles classifies the phases using the finite-size magnetization" }],
    [{ text: "Why |m| is there at all: ", bold: true }, { text: "|m| ∼ L^(−η/2) below T_BKT, with η ≤ 1/4: it vanishes, but slowly" }],
    [{ text: "Check at T = 0.90: ", bold: true }, { text: "|m| = 0.778 (L = 8) → 0.658 (L = 32); ratio 0.846 vs 0.841 predicted" }],
  ], { x: 0.5, y: 1.3, w: 4.9, h: 3.8 }, 15);
  image(s, "s03_magnetisation.png", { x: 5.6, y: 1.2, w: 3.9, h: 3.9 });
  source(s, "Sources: Hu et al., Phys. Rev. E 95, 062122 (2017); Beach et al., Phys. Rev. B 97, 045207 (2018). Results summary §0, §9.");
}

// 4. Monte Carlo validation
{
  const s = content(4);
  title(s, "The Monte Carlo data reproduce T_BKT to within 1.2σ", 23);
  image(s, "s04_helicity.png", { x: 0.5, y: 1.15, w: 4.35, h: 3.3 });
  image(s, "s04_tbkt.png", { x: 5.15, y: 1.15, w: 4.35, h: 3.3 });
  s.addText([
    { text: "T_BKT = 0.9001 (+0.0023 / −0.0059)", options: { bold: true, color: C.accent } },
    { text: "   vs 0.8929 (Hasenbusch 2005). Wolff sampler, L = 8–32; systematic from eight fit variants." },
  ], { x: 0.5, y: 4.55, w: 9.0, h: 0.5, fontFace: BODY, fontSize: 15, color: C.ink, margin: 0, isTextBox: true });
  source(s, "Υ is an ensemble quantity, used only for this check. Results summary §0; Hasenbusch, J. Phys. A 38, 5869 (2005).");
}

// 5. Setup
{
  const s = content(5);
  title(s, "Setup: three models, two measurements");
  const steps = ["(cos θ, sin θ)\n2 × L × L", "Encoder\n3 conv layers", "μ, σ", "z\n(d = 4)", "Decoder", "Rebuilt\nsnapshot"];
  const w = 1.25, gap = 0.3, y = 1.3, h = 0.8;
  steps.forEach((t, i) => {
    const x = 0.5 + i * (w + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: i === 3 ? C.accent : C.bg }, line: { color: i === 3 ? C.accent : C.rule, width: 1 } });
    s.addText(t, { x, y, w, h, fontFace: BODY, fontSize: 13, bold: i === 3, color: i === 3 ? "FFFFFF" : C.ink, align: "center", valign: "middle", margin: 2, isTextBox: true });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.LINE, { x: x + w + 0.04, y: y + h / 2, w: gap - 0.08, h: 0, line: { color: C.muted, width: 1.5, endArrowType: "triangle" } });
    }
  });
  s.addText([
    { text: "Loss  ", options: { bold: true, color: C.accent } },
    { text: "𝓛 = Σ over sites and channels (x − x̂)² + β_KL · D_KL(q(z|x) ‖ N(0, I)), averaged over the batch", options: {} },
  ], { x: 0.5, y: 2.35, w: 9.0, h: 0.45, fontFace: BODY, fontSize: 16, color: C.ink, margin: 0, isTextBox: true });
  card(s, { x: 0.5, y: 2.95, w: 2.85, h: 1.45 }, "β-VAE", ["β_KL from 0.01 to 300", "3 seeds each"]);
  card(s, { x: 3.575, y: 2.95, w: 2.85, h: 1.45 }, "Autoencoder", ["Same network", "No KL term, deterministic code"]);
  card(s, { x: 6.65, y: 2.95, w: 2.85, h: 1.45 }, "PCA", ["Same number of components", "Linear baseline"]);
  s.addText([
    { text: "Measured: ", options: { bold: true } },
    { text: "vortex slope of reconstructions, and probes on z. 9,600 held-out configurations per L; decoded from μ. Width sweep d = 8–64 at L = 16." },
  ], { x: 0.5, y: 4.55, w: 9.0, h: 0.55, fontFace: BODY, fontSize: 14, color: C.ink, margin: 0, isTextBox: true });
}

// 6. No vortices at d = 4
{
  const s = content(6);
  title(s, "At 4 latent dimensions, no model rebuilds vortices");
  image(s, "s06_reconstructions.png", { x: 0.5, y: 1.15, w: 9.0, h: 2.65 });
  stat(s, { x: 0.5, y: 3.95, w: 4.3, h: 1.2 }, "≤ 0.052", "vortex slope for every model, β_KL and L (1 = kept, 0 = lost)");
  stat(s, { x: 5.2, y: 3.95, w: 4.3, h: 1.2 }, "1,237 of 9,600", "AE reconstructions (13%) with any defect at L = 32, against 7,594 originals (79%)");
  source(s, "Original (18 defects; median at this T is 50), AE, β-VAE at β_KL = 1 and 100, all 0 defects. T = 1.10, L = 32. Results summary §1.");
}

// 7. Collapse
{
  const s = content(7);
  title(s, "Collapse depends on β_KL/(2L²), not β_KL alone");
  image(s, "s07_collapse.png", { x: 0.5, y: 1.2, w: 5.9, h: 3.8 }, "left");
  bullets(s, [
    [{ text: "Collapse starts at β_KL = 3 ", bold: true }, { text: "for L = 8 and 100 for L = 32: a factor of 33" }],
    [{ text: "The squared error sums 2L² numbers; ", bold: true }, { text: "the KL term is one number" }],
    [{ text: "Against β_KL/(2L²), ", bold: true }, { text: "all four sizes fall on one curve" }],
  ], { x: 6.6, y: 1.4, w: 2.9, h: 3.6 }, 15);
  source(s, "Blue: L = 8; orange: 16; green: 24; pink: 32. Active unit: KL > 0.01 nats. Results summary §1, §7.");
}

// 8. Linear blindness
{
  const s = content(8);
  title(s, "A linear probe cannot see |m|, T or ρᵥ, by symmetry", 23);
  image(s, "s08_linear_probe.png", { x: 0.5, y: 1.2, w: 5.2, h: 3.8 }, "left");
  bullets(s, [
    [{ text: "The code is mostly the magnetization direction: ", bold: true }, { text: "z ≈ A |m| (cos φ, sin φ)" }],
    [{ text: "O(2) symmetry: ", bold: true }, { text: "φ is uniform and independent of |m|, T and ρᵥ" }],
    [{ text: "Cov(z, f) ∝ E[|m| f] · E[(cos φ, sin φ)] = 0", bold: true }],
    [{ text: "PCA: ", bold: true }, { text: "Pearson r with |m| is 0.009, yet the mutual information is 0.79 nats" }],
  ], { x: 5.9, y: 1.35, w: 3.6, h: 3.7 }, 14);
  source(s, "Linear R², pooled over temperature, L = 32. Results summary §2.1–2.2, §5.");
}

// 9. Nonlinear probes
{
  const s = content(9);
  title(s, "The code keeps |m| and loses local structure");
  image(s, "s09_probes.png", { x: 0.5, y: 1.15, w: 5.9, h: 3.95 }, "left");
  card(s, { x: 6.65, y: 1.3, w: 2.85, h: 2.3 }, "Best-probe test R²", [
    [{ text: "Global |m|: ", bold: true }, { text: "0.17–0.38 for every AE and β-VAE" }],
    [{ text: "Local ρᵥ and energy: ", bold: true }, { text: "both below 0.04, up to d = 64" }],
  ]);
  s.addText("Targets are residuals within each temperature, so knowing T alone scores zero. Dashed line: the pre-registered 0.05 cutoff.", {
    x: 6.65, y: 3.8, w: 2.85, h: 1.3, fontFace: BODY, fontSize: 13, color: C.ink, margin: 0, isTextBox: true, valign: "top",
  });
  source(s, "L = 32, d = 4; top: ρᵥ residual, bottom: |m| residual. Results summary §2.3 (rule: commit 1a55802).");
}

// 10. Capacity curve
{
  const s = content(10);
  title(s, "Half the vortex density takes 25–30% of dims");
  image(s, "s11_capacity.png", { x: 0.5, y: 1.15, w: 5.4, h: 3.95 }, "left");
  stat(s, { x: 6.1, y: 1.35, w: 3.4, h: 1.2 }, "25–30%", "of the PCA spectrum to reach a vortex slope of 0.5");
  bullets(s, [
    "k ≈ 150 of 512 at L = 16",
    "k ≈ 550 of 2048 at L = 32",
    "A 4-dimensional code is 0.8% (L = 16) and 0.2% (L = 32) of the full dimensionality",
  ], { x: 6.1, y: 2.75, w: 3.4, h: 2.3 }, 15);
  source(s, "PCA reconstructs exactly at k = 2N, so the curve ends at 1. Results summary §2b.");
}

// 11. Objective indifference
{
  const s = content(11);
  title(s, "The squared-error loss gives no reason to keep vortices", 23);
  // Bars drawn as shapes: Google's import replaces chart category labels with 1, 2, 3.
  const bars = [
    ["Delete 86% of vortices", 0.252, C.accent],
    ["Trained AE's error", 0.446, "8A8A8A"],
    ["PCA's error", 0.459, "8A8A8A"],
  ];
  const x0 = 2.55, full = 3.0, max = 0.5;
  bars.forEach(([label, v, color], i) => {
    const y = 1.3 + i * 0.85;
    s.addText(label, { x: 0.5, y, w: 1.95, h: 0.6, fontFace: BODY, fontSize: 14, bold: i === 0, color: C.ink, align: "right", valign: "middle", margin: 0, isTextBox: true });
    s.addShape(pres.shapes.RECTANGLE, { x: x0, y: y + 0.05, w: full * v / max, h: 0.5, fill: { color }, line: { color } });
    s.addText(v.toFixed(3), { x: x0 + full * v / max + 0.08, y, w: 0.8, h: 0.6, fontFace: BODY, fontSize: 15, bold: true, color: C.ink, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("squared error per component (the loss's own units)", { x: x0, y: 3.8, w: 3.6, h: 0.25, fontFace: BODY, fontSize: 11, color: C.muted, margin: 0, isTextBox: true });
  s.addText("A nearly vortex-free copy of the true configuration scores better than the models' own reconstructions.", {
    x: 6.15, y: 1.35, w: 3.35, h: 2.4, fontFace: HEAD, fontSize: 17, bold: true, color: C.ink, margin: 0, isTextBox: true, valign: "top",
  });
  table(s, [
    ["L = 32", "below T_BKT", "near T_BKT", "above T_BKT"],
    ["ρᵥ", "0.0015", "0.0117", "0.0694"],
    ["squared error of the quench", "0.139", "0.214", "0.360"],
  ], { x: 0.5, y: 4.1, w: 7.2, colW: [2.7, 1.5, 1.5, 1.5], rowH: 0.3 }, { numCols: [1, 2, 3], fontSize: 13 });
  source(s, "Deletion = 10 relaxation steps toward T = 0. They also smooth spin waves, so 0.252 is an upper bound. Results summary §2c.");
}

// 12. Width sweep
{
  const s = content(12);
  title(s, "At d = 64, the KL term lowers the vortex slope 40%");
  image(s, "s13_width_sweep.png", { x: 0.5, y: 1.15, w: 5.4, h: 3.95 }, "left");
  bullets(s, [
    [{ text: "d = 64: ", bold: true }, { text: "AE 0.341, β-VAE 0.206, PCA 0.271" }],
    [{ text: "β-VAE below the AE: ", bold: true }, { text: "no difference at d = 4–8, then 7% at 16, 17% at 32, 40% at 64" }],
    [{ text: "The AE's slope rises 15× ", bold: true }, { text: "from d = 4 to 64 and is still climbing" }],
    [{ text: "The AE passes PCA ", bold: true }, { text: "from d = 16; the β-VAE is below PCA at 32 and 64" }],
  ], { x: 6.1, y: 1.35, w: 3.4, h: 3.75 }, 14);
  source(s, "L = 16, β_KL = 1, 3 seeds. Results summary §8b.");
}

// 13. Location matching
{
  const s = content(13);
  title(s, "Vortices are left out, not misplaced");
  image(s, "s14_matched.png", { x: 0.5, y: 1.15, w: 9.0, h: 3.0 });
  table(s, [
    ["d = 64, L = 16", "precision", "chance", "one-to-one recall", "defects drawn"],
    ["AE", "0.915", "0.342", "0.309", "28,346"],
    ["β-VAE, β_KL = 1", "0.939", "0.377", "0.168", "14,960"],
  ], { x: 0.5, y: 4.2, w: 9.0, colW: [2.4, 1.4, 1.3, 2.1, 1.8], rowH: 0.3 }, { numCols: [1, 2, 3, 4], fontSize: 13 });
  source(s, "Recall is 46% lower; the density slope is 40% lower. They are different metrics. Stage 6, Part D.");
}

// 14. Limits and next steps
{
  const s = content(14);
  title(s, "Limits and next steps");
  card(s, { x: 0.5, y: 1.35, w: 4.35, h: 2.7 }, "Not shown", [
    "Where the slope saturates: still climbing at d = 64, L = 16 only",
    "Anything firm at β_KL ≥ 100 (3 seeds)",
    "What the small leftover probe signal is (mostly L = 32)",
    "A feature at T_BKT: error rises fastest near T ≈ 1.08",
  ], 17, "EEF1F4");
  card(s, { x: 5.15, y: 1.35, w: 4.35, h: 2.7 }, "Next", [
    "Rotate each configuration so m points along x",
    "Add a loss term on plaquette winding",
    "Sweep past d = 64 and at L = 32; larger L for T_BKT",
  ], 17);
}

// 15. Where this fits
{
  const s = content(15);
  title(s, "Where this fits");
  card(s, { x: 0.5, y: 1.4, w: 2.85, h: 2.2 }, "From class", [
    "PCA",
    "Autoencoders and VAEs",
    "KL divergence, mutual information",
    "Regression and kNN probes",
  ], 14);
  card(s, { x: 3.575, y: 1.4, w: 2.85, h: 2.2 }, "Stuff I had to learn", [
    "BKT and the helicity modulus",
    "Wolff Monte Carlo, finite-size scaling",
    "The symmetry trick that blinds linear probes",
    "KSG mutual information",
  ], 14);
  card(s, { x: 6.65, y: 1.4, w: 2.85, h: 2.2 }, "Other places it'd show up", [
    "Vortices in superfluid and superconducting films",
    "Dislocations in 2D melting",
    "Skyrmions in magnets",
    "Vortices in turbulence data",
  ], 14);
  source(s, "Same problem in all of them: MSE plus a small latent smooths out small defects.");
}

// 16. Takeaway: the answer, the two numbers behind it, and why.
{
  const s = content(16);
  title(s, "Takeaway");
  s.addText("Width decides first. KL then trims what a wide code keeps.", {
    x: 0.5, y: 1.05, w: 8.45, h: 0.65, fontFace: BODY, fontSize: 19, bold: true, color: C.ink,
    margin: 0, isTextBox: true, valign: "top",
  });
  const head = (text, x, y, w) => s.addText(text.toUpperCase(), {
    x, y, w, h: 0.25, fontFace: BODY, fontSize: 11, bold: true, color: C.accent, charSpacing: 1,
    margin: 0, isTextBox: true, valign: "top",
  });
  head("Small code (4 dims)", 0.5, 1.75, 4.2);
  stat(s, { x: 0.5, y: 2.02, w: 4.2, h: 1.25 }, "≤ 0.052",
    "vortex slope for every model: β-VAE at any β_KL, plain AE and PCA alike (1 = all kept)");
  head("Wide code (64 dims, L = 16, β_KL = 1)", 5.15, 1.75, 4.35);
  stat(s, { x: 5.15, y: 2.02, w: 4.35, h: 1.25 }, "−40%",
    "lower vortex slope than the same network without KL (0.206 vs 0.341); 9 in 10 vortices it draws are correctly placed");
  head("Why the small code loses them", 0.5, 3.5, 9.0);
  const why = [
    ["Too narrow. ", "Half the vortex density takes 25–30% of all dims; 4 dims is under 1%."],
    ["Loss doesn't care. ", "Deleting 86% of the vortices costs less squared error than the models make."],
    ["Spent on global modes. ", "The code holds the magnetization's direction and size, and loses local structure."],
  ];
  why.forEach(([lead, rest], i) => s.addText([
    { text: lead, options: { bold: true } }, { text: rest },
  ], {
    x: 0.5 + i * 3.05, y: 3.8, w: 2.85, h: 1.2, fontFace: BODY, fontSize: 13, color: C.ink,
    margin: 0, isTextBox: true, valign: "top",
  }));
  source(s, "AI use (Claude Code) is itemized in AI_USE.md. Results summary §1, §2b, §2c, §8b.");
}

// ---------------------------------------------------------------- backup
{
  const s = pres.addSlide({ masterName: "PLAIN" });
  s.addText("Backup", { x: 0.5, y: 2.4, w: 8.6, h: 0.9, fontFace: HEAD, fontSize: 32, bold: true, color: C.ink, margin: 0, isTextBox: true });
}
// B1. Energy and global controls
{
  const s = content("B1");
  title(s, "Backup: z adds little past the energy controls");
  table(s, [
    ["model", "L = 16", "L = 32"],
    ["AE", "+0.020 → +0.000", "+0.026 → +0.012"],
    ["β-VAE, β_KL = 1", "+0.016 → −0.003", "+0.024 → +0.010"],
    ["β-VAE, β_KL = 100", "+0.042 → +0.008", "+0.033 → +0.016"],
    ["PCA", "+0.059 → +0.019", "+0.057 → +0.028"],
  ], { x: 0.5, y: 1.3, w: 5.6, colW: [1.9, 1.85, 1.85], rowH: 0.4 }, { numCols: [1, 2], highlightCol: 1 });
  bullets(s, [
    [{ text: "ΔR² = R²(ρᵥ | z + C) − R²(ρᵥ | C)", bold: true }],
    [{ text: "Left of the arrow: ", bold: true }, { text: "C = energy. Right: C = energy + |m| + three lowest Fourier shells" }],
    [{ text: "Leftover at L = 32, and at L = 16 for β_KL = 100 ", bold: true }, { text: "(≤ 0.017 for AE and β-VAE): information beyond those modes, not called vortex information" }],
  ], { x: 6.35, y: 1.3, w: 3.15, h: 3.8 }, 14);
  s.addText("Within a temperature, energy alone predicts the ρᵥ residual at R² ≈ 0.44–0.46, because vortices cost energy.", {
    x: 0.5, y: 3.55, w: 5.6, h: 0.8, fontFace: BODY, fontSize: 14, color: C.ink, margin: 0, isTextBox: true,
  });
  source(s, "MLP probe, d = 4. Rules committed before each run (38a86d3, 06a775b). Results summary §2.3.");
}

// B2. Pre-registration and corrections
{
  const s = content("B2");
  title(s, "Backup: pre-registered rules and review changes");
  card(s, { x: 0.5, y: 1.35, w: 4.35, h: 3.6 }, "Committed before the runs", [
    [{ text: "Probe rule (1a55802): ", bold: true }, { text: "recovered = R² ≥ 0.05 with CI above 0; otherwise a weak trace" }],
    [{ text: "Control rules ", bold: true }, { text: "(38a86d3, 06a775b), including the wording of a yes" }],
    [{ text: "Outcome: ", bold: true }, { text: "none of the three pre-registered outcomes matched exactly, and that is how it is reported" }],
  ], 16);
  card(s, { x: 5.15, y: 1.35, w: 4.35, h: 3.6 }, "Changed after review", [
    [{ text: "\"Absent\" → ", bold: true }, { text: "not linearly decodable; a weak trace nonlinearly" }],
    [{ text: "PCA \"3–6× more\" → ", bold: true }, { text: "artifact of pooling across T (0.187 → 0.020 nats)" }],
    [{ text: "Bit budget → ", bold: true }, { text: "254 bits, 6.3× short, β-VAE only" }],
    [{ text: "T_BKT → ", bold: true }, { text: "fit systematics added: 3.2σ → 1.2σ" }],
  ], 16);
}

{
  const s = content("B3");
  title(s, "Backup: error rises fastest above T_BKT, not at it");
  image(s, "b1_error_L32.png", { x: 0.5, y: 1.15, w: 4.6, h: 3.95 }, "left");
  bullets(s, [
    "Every model's error rises most steeply near T ≈ 1.08, where the specific heat peaks",
    "T_BKT ≈ 0.89–0.90 shows no feature",
    "I(z; ρᵥ | T) is also flat through T_BKT",
  ], { x: 5.4, y: 1.35, w: 4.1, h: 3.7 }, 15);
  source(s, "L = 32; one curve per model and β_KL. Results summary §6.");
}
{
  const s = content("B4");
  title(s, "Backup: the eight T_BKT fit variants");
  table(s, [
    ["form", "sizes", "interp.", "T_BKT", "stat", "χ²/dof"],
    ["a/(ln L)²", "8–32", "linear", "0.9001", "0.0023", "0.13/2"],
    ["a/(ln L)²", "8–32", "quadratic", "0.9002", "0.0024", "1.28/2"],
    ["a/(ln L)²", "16–32", "linear", "0.8985", "0.0055", "0.02/1"],
    ["a/(ln L)²", "16–32", "quadratic", "0.8959", "0.0062", "0.70/1"],
    ["a/(ln L + c)²", "8–32", "linear", "0.8956", "0.0762", "0.04/1"],
    ["a/(ln L + c)²", "8–32", "quadratic", "0.8892", "0.0867", "0.90/1"],
    ["a/(ln L + c)²", "16–32", "linear", "0.9051", "0.2307", "0 dof"],
    ["a/(ln L + c)²", "16–32", "quadratic", "0.9130", "0.1763", "0 dof"],
  ], { x: 0.5, y: 1.2, w: 9.0, colW: [2.0, 1.1, 1.4, 1.4, 1.4, 1.7], rowH: 0.36 }, { numCols: [3, 4, 5], fontSize: 13 });
  source(s, "sys = half the range of variants with ≥ 1 dof; applied downward only. Form A alone gives 2.3σ. Results summary §0.");
}
{
  const s = content("B5");
  title(s, "Backup: pooling across T inflated the old MI numbers", 23);
  table(s, [
    ["L = 32, d = 4, ρᵥ", "pooled, per-dim max", "pooled, full z", "per-T, per-dim max", "per-T, full z"],
    ["PCA", "0.187", "0.264", "0.020", "0.016"],
    ["AE", "0.025", "0.121", "0.009", "−0.002"],
  ], { x: 0.5, y: 1.15, w: 9.0, colW: [2.2, 1.9, 1.5, 1.9, 1.5], rowH: 0.32 }, { numCols: [1, 2, 3, 4], highlightCol: 4, fontSize: 12 });
  image(s, "b3_ksg_per_T.png", { x: 0.5, y: 2.2, w: 9.0, h: 2.5 });
  s.addText("Per-T spread still depends on T, so pooling inflates MI. KSG at n = 300 recovers 78% of a true 0.2 nats at d = 4, 30% at d = 16, 6% at d = 64.", {
    x: 0.5, y: 4.72, w: 9.0, h: 0.45, fontFace: BODY, fontSize: 12, color: C.ink, margin: 0, isTextBox: true,
  });
  source(s, "Table: KSG k = 3. Plot: I(z; y | T) per bin, k = 5, L = 32, d = 4. Stage 6, Part C.");
}
{
  const s = content("B6");
  title(s, "Backup: the β-VAE's channel is 6.3× too small");
  stat(s, { x: 0.5, y: 1.4, w: 4.3, h: 1.3 }, "≈ 254 bits", "to place 36 defects among 1024 plaquettes, with signs (L = 32)");
  stat(s, { x: 5.2, y: 1.4, w: 4.3, h: 1.3 }, "40 bits", "the β_KL = 0.01 latent carries (KL = 28 nats)", C.green);
  bullets(s, [
    "Pair correlations lower the true requirement, so 6.3× is an upper bound on the shortfall",
    "Applies to the β-VAE only: the AE and PCA have deterministic codes with no channel limit",
  ], { x: 0.5, y: 3.1, w: 9.0, h: 1.9 }, 15);
  source(s, "Results summary §2.5.");
}

pres.writeFile({ fileName: outPath }).then(f => {
  // pptxgenjs writes folder entries into the zip; Drive and OneDrive choke on them.
  require("child_process").execFileSync("zip", ["-dq", f, "*/"]);
  console.log("wrote", f);
});
