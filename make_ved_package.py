"""
Command 207 - pack everything the OSF registration of the VED test needs. Runs no analysis and changes no file.

Needs VED_plan.pdf and VED_plan.docx in the same folder. Usage (from D:\\hiwa\\IOT02):   python make_ved_package.py
Writes results\\ved\\ved_osf_package.zip
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
out = root / "results" / "ved"
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()  # noqa: E731

if any((root / "raw" / "ved").rglob("*")):
    sys.exit("raw\\ved is not empty. VED must not be here before the registration.")
extra = [root / "VED_plan.pdf", root / "VED_plan.docx", out / "freeze.json", out / "ved_rehearsal_report.txt"]
missing = [str(f) for f in extra if not f.exists()]
if missing:
    sys.exit(f"Missing: {missing}")
if sha(out / "freeze.json") != "1728ff46ab1f6c6e90c49a0e4375cee1773cd6110dc6b8d3bed109e722b1303c":
    sys.exit("freeze.json is not the one written in the plan. 'prepare' was run again: send the new output.")
frozen = {Path(f): h for f, h in json.loads((out / "freeze.json").read_text(encoding="utf-8"))["files"].items()}
changed = [f.name for f, h in frozen.items() if not f.exists() or sha(f) != h]
if changed:
    sys.exit(f"Changed since 'prepare': {changed}")
if "The rehearsal passes if this line is reached." not in (out / "ved_rehearsal_report.txt").read_text(encoding="utf-8"):
    sys.exit("The rehearsal report is not complete.")
earlier = [root / f"{n}.py" for n in ("check177_road_only", "check178_teacher", "check180_audit", "check182_ladder", "check184_reliability",
                                      "post_confirm_diagnostics", "check199_drivers", "check200_driver_fair", "check201_source")]
missing = [f.name for f in earlier if not f.exists()]
if missing:
    sys.exit(f"Earlier exploratory scripts missing: {missing}")
pack = sorted({f.resolve() for f in extra + list(frozen) + earlier})
target = out / "ved_osf_package.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for f in pack:
        z.write(f, f.relative_to(root).as_posix())
print(f"PACKAGE READY: {len(pack)} files, {target.stat().st_size / 1e6:.1f} MB, all hashes agree")
print(target)
print("sha256", sha(target))
