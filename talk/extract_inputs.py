"""Write the inputs.json that build_deck.js reads.

  python3 talk/extract_inputs.py > inputs.json
  node talk/build_deck.js inputs.json talk/bkt_vae_talk.pptx

notes: speaker notes per slide from outline.md (the "> " block under
"**Speaker notes:**", paragraphs separated by blank lines).
dims: pixel size of every figure in talk/slide_figures/ (via macOS sips).
"""
import json, re, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
outline = (here / "outline.md").read_text()

notes = {}
for m in re.finditer(r"^## Slide (\d+):.*?(?=^## |\Z)", outline, re.S | re.M):
    block = m.group(0).split("**Speaker notes:**", 1)
    if len(block) < 2:
        continue
    paras, cur = [], []
    for line in block[1].splitlines():
        if not line.startswith(">"):
            if cur and line.strip() == "---":
                break
            continue
        text = line[1:].strip()
        if text:
            cur.append(text)
        elif cur:
            paras.append(" ".join(cur)); cur = []
    if cur:
        paras.append(" ".join(cur))
    notes[m.group(1)] = "\n\n".join(paras)

dims = {}
for f in sorted((here / "slide_figures").glob("*.png")):
    out = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(f)],
                         capture_output=True, text=True, check=True).stdout
    w = int(re.search(r"pixelWidth: (\d+)", out).group(1))
    h = int(re.search(r"pixelHeight: (\d+)", out).group(1))
    dims[f.name] = [w, h]

json.dump({"notes": notes, "dims": dims}, sys.stdout, ensure_ascii=False, indent=1)
