"""Write the inputs.json that build_deck.js reads.

  python3 talk/extract_inputs.py > inputs.json
  node talk/build_deck.js inputs.json talk/bkt_vae_talk.pptx

notes: speaker notes per slide from speaker_notes.md, keyed "1".."16" for the
main slides and "B1".."B6" for the backups. Everything under the heading goes
in, with ** removed.
dims: pixel size of every figure in talk/slide_figures/ (via macOS sips).
"""
import json, re, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
text = (here / "speaker_notes.md").read_text()

notes = {}
for m in re.finditer(r"^## (?:Slide (\d+)|Backup (B\d+)):[^\n]*\n(.*?)(?=^## |\Z)", text, re.S | re.M):
    key = m.group(1) or m.group(2)
    body = m.group(3).replace("**", "")
    body = re.sub(r"\n-{3,}\s*$", "", body.strip()).strip()
    notes[key] = re.sub(r"\n{3,}", "\n\n", body)

dims = {}
for f in sorted(list((here / "slide_figures").glob("*.png")) + list((here / "slide_figures").glob("*.gif"))):
    out = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(f)],
                         capture_output=True, text=True, check=True).stdout
    w = int(re.search(r"pixelWidth: (\d+)", out).group(1))
    h = int(re.search(r"pixelHeight: (\d+)", out).group(1))
    dims[f.name] = [w, h]

json.dump({"notes": notes, "dims": dims}, sys.stdout, ensure_ascii=False, indent=1)
