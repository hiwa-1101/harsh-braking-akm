"""
Check that the code in this repository is the code that produced the frozen results.

Every .py file in the repository is hashed (sha256) and compared with the hashes recorded in
freeze/FREEZE_v1.json and freeze/FREEZE_v2.json, which were written before the paper was drafted.

Usage (from the repository folder):   python verify_repo.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent
# scripts changed on purpose after Freeze v2 (figures and tables only; no result is recomputed)
CHANGED_AFTER_FREEZE = {"make_figures.py": "figure layout and labels edited while writing the paper",
                        "verify_repo.py": "written for this repository"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frozen_code_hashes() -> dict[str, str]:
    out = {}
    for name in ("FREEZE_v1.json", "FREEZE_v2.json"):          # v2 wins where both list a file
        f = REPO / "freeze" / name
        if not f.exists():
            print(f"missing: freeze/{name}")
            continue
        for e in json.loads(f.read_text(encoding="utf-8"))["files"]:
            p = e["path"].replace("\\", "/")
            if p.endswith(".py"):
                out[p] = e["sha256"]
    return out


def main():
    frozen = frozen_code_hashes()
    match, changed, new = [], [], []
    for p in sorted(REPO.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(REPO).as_posix()
        if rel not in frozen:
            new.append(rel)
        elif sha256(p) == frozen[rel]:
            match.append(rel)
        else:
            changed.append(rel)
    missing = sorted(set(frozen) - set(match) - set(changed))
    print(f"identical to the frozen version: {len(match)}")
    for r in changed:
        print(f"CHANGED after the freeze: {r}  ({CHANGED_AFTER_FREEZE.get(Path(r).name, 'NOT EXPECTED - check')})")
    for r in new:
        print(f"not in the freeze: {r}  ({CHANGED_AFTER_FREEZE.get(Path(r).name, 'NOT EXPECTED - check')})")
    for r in missing:
        print(f"frozen but missing from the repository: {r}")
    bad = [r for r in changed + new if Path(r).name not in CHANGED_AFTER_FREEZE] + missing
    print("RESULT:", "OK" if not bad else f"{len(bad)} unexpected difference(s)")


if __name__ == "__main__":
    main()
