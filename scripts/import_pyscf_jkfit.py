#!/usr/bin/env python3
"""Import Weigend's aug-cc-pVXZ-JKFIT sets, which the Basis Set Exchange lacks.

BSE (package 0.12 and its REST API, checked 2026-10-29) carries cc-pVXZ-JKFIT
but no aug- variant. The data are Weigend's (PCCP 4, 4285 (2002)), distributed
via Molpro's ``weigend_jkfit.libmol`` (11 Feb 2010); this script takes them from
PySCF (Apache-2.0), ``pyscf/gto/basis/aug-cc-pv?z-jkfit.dat``. Per that header
the DZ sets are the TZ sets truncated (not published) and Ne/Ar/Kr are
extrapolated.

It converts PySCF's NWChem-format file, taken at a pinned commit, to the
BSE-JSON layout of ``crates/ferric-core/src/basis/bundled/`` with the digit
strings untouched, then compares the result shell by shell with what PySCF's own
parser returns (bit-identical doubles). It refuses to write anything if one
value differs.

    python -I scripts/import_pyscf_jkfit.py --pyscf-dir DIR --sha SHA

where DIR holds ``aug-cc-pv{d,t,q}z-jkfit.dat`` from
``https://raw.githubusercontent.com/pyscf/pyscf/<SHA>/pyscf/gto/basis/``.
Run with an interpreter that has PySCF (the repo's .venv does).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from pyscf import gto
from pyscf.data.elements import ELEMENTS

ROOT = Path(__file__).resolve().parent.parent
BUNDLED = ROOT / "crates/ferric-core/src/basis/bundled"
PROVENANCE = ROOT / "crates/ferric-core/src/basis/provenance.json"
EXTRAPOLATED = [10, 18, 36]  # Ne, Ar, Kr: extrapolated, not published
L_OF = {"S": 0, "P": 1, "D": 2, "F": 3, "G": 4, "H": 5, "I": 6}
NAMES = {"aug-cc-pvdz-jkfit": "aug-cc-pVDZ-JKFIT", "aug-cc-pvtz-jkfit": "aug-cc-pVTZ-JKFIT",
         "aug-cc-pvqz-jkfit": "aug-cc-pVQZ-JKFIT"}  # fmt: skip


def parse_nwchem(text: str) -> dict[int, list[tuple[int, list[str], list[str]]]]:
    """NWChem basis text -> {Z: [(l, exponents, coefficients)]}, strings kept."""
    out: dict[int, list] = {}
    for line in text.splitlines():
        tok = line.split("#")[0].split()
        if not tok or tok[0].upper() in ("BASIS", "END"):
            continue
        if tok[0].isalpha():
            assert len(tok) == 2, f"expected 'element shell', got {line!r}"
            z, ang = ELEMENTS.index(tok[0].capitalize()), L_OF[tok[1].upper()]
            out.setdefault(z, []).append((ang, [], []))
        else:
            assert len(tok) == 2, f"not a 1-column shell: {line!r}"
            _, exponents, coefficients = out[z][-1]
            exponents.append(tok[0].replace("D", "E"))
            coefficients.append(tok[1].replace("D", "E"))
    return out


def same_as_pyscf(stem: str, data: dict) -> list[str]:
    """Disagreements between the converted data and PySCF's own parser."""
    problems = []
    for z, shells in data.items():
        sym = ELEMENTS[z]
        ref = gto.basis.load(stem, sym)
        mine = sorted(
            (ang, tuple(map(float, e)), tuple(map(float, c))) for ang, e, c in shells
        )
        theirs = sorted(
            (b[0], tuple(p[0] for p in b[1:]), tuple(p[1] for p in b[1:])) for b in ref
        )
        if len(mine) != len(theirs):
            problems.append(f"{stem} {sym}: {len(mine)} shells vs PySCF {len(theirs)}")
            continue
        for a, b in zip(mine, theirs):
            vals = list(zip(a[1] + a[2], b[1] + b[2]))
            if a[0] != b[0] or len(a[1]) != len(b[1]):
                problems.append(f"{stem} {sym}: shell shape differs")
            elif any(
                x != y for x, y in vals
            ):  # exact: same digits parse to the same double
                problems.append(f"{stem} {sym} l={a[0]}: values differ")
    return problems


def to_bse_json(stem: str, data: dict, sha: str) -> dict:
    url = f"https://github.com/pyscf/pyscf/blob/{sha}/pyscf/gto/basis/{stem}.dat"
    elements = {
        str(z): {
            "electron_shells": [
                {
                    "function_type": "gto_spherical" if ang >= 2 else "gto",
                    "region": "",
                    "angular_momentum": [ang],
                    "exponents": e,
                    "coefficients": [c],
                }
                for ang, e, c in shells
            ]
        }
        for z, shells in sorted(data.items())
    }
    return {
        "molssi_bse_schema": {"schema_type": "complete", "schema_version": "0.1"},
        "revision_description": (
            f"NOT from the Basis Set Exchange (it has no aug-cc-pVXZ-JKFIT). Data "
            f"from PySCF {url} (Molpro weigend_jkfit.libmol, 11 Feb 2010), "
            "converted by scripts/import_pyscf_jkfit.py. Ne/Ar/Kr are "
            "extrapolated; the DZ set is the TZ set truncated (per that header)."
        ),
        "revision_date": "2010-02-11",
        "elements": elements,
        "version": "pyscf-" + sha[:12],
        "function_types": ["gto", "gto_spherical"],
        "names": [NAMES[stem]],
        "tags": [],
        "family": "dunning",
        "description": NAMES[stem] + " (Weigend 2002) J/K fitting",
        "role": "jkfit",
        "auxiliaries": {},
        "name": NAMES[stem],
    }


def provenance_record(stem: str, data: dict, sha: str) -> dict:
    rec = {
        "file": f"{stem}.json",
        "source": "pyscf",
        "not_in_bse": True,
        "name": NAMES[stem],
        "pyscf_commit": sha,
        "url": f"https://github.com/pyscf/pyscf/blob/{sha}/pyscf/gto/basis/{stem}.dat",
        "origin": "Molpro weigend_jkfit.libmol, 11 February 2010",
        "reference": "F. Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002)",
        "cross_check": "bit-identical to what PySCF's parser returns (import_pyscf_jkfit.py)",
        "role": "jkfit",
        "elements": sorted(data),
        "extrapolated_elements": [z for z in EXTRAPOLATED if z in data],
    }
    if stem == "aug-cc-pvdz-jkfit":
        rec["truncated_from"] = (
            "aug-cc-pVTZ-JKFIT: not published; formed by dropping the highest "
            "angular momentum of the TZ set (per the Molpro/PySCF header)"
        )
    return rec


def _target_mode(path: Path) -> int:
    """Mode for the replacement: the destination's own, or 0o666 under the umask."""
    try:
        return path.stat().st_mode & 0o777
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


def write_atomic(path: Path, text: str) -> None:
    """Write via a unique sibling temp file and rename, so a crash or a concurrent
    writer leaves either the old or the new file, never a partial one."""
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.chmod(tmp, _target_mode(path))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def update_provenance(records: list[dict]) -> None:
    prov = json.loads(PROVENANCE.read_text())
    new = {r["file"]: r for r in records}
    kept = [new.pop(r["file"], r) for r in prov["sets"]]  # replaced in place
    prov["sets"] = kept + list(new.values())
    write_atomic(PROVENANCE, json.dumps(prov, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pyscf-dir", type=Path, required=True)
    ap.add_argument("--sha", required=True, help="pyscf commit the files came from")
    args = ap.parse_args()
    # All-or-nothing: every set is converted and cross-checked in memory, and
    # nothing (JSON or provenance) is written unless the whole batch passes.
    # Writing as we go left an earlier set's JSON on disk with no provenance
    # record whenever a later set failed.
    bad, docs, records = [], {}, []
    for stem in NAMES:
        data = parse_nwchem((args.pyscf_dir / f"{stem}.dat").read_text())
        problems = same_as_pyscf(stem, data)
        print(
            f"{stem}: {len(data)} elements, PySCF cross-check: {problems or 'identical'}"
        )
        if problems:
            bad += problems
            continue
        docs[stem] = to_bse_json(stem, data, args.sha)
        records.append(provenance_record(stem, data, args.sha))
    if bad:
        print("ERROR: cross-check failed; nothing written")
        return 1
    for stem, doc in docs.items():
        write_atomic(BUNDLED / f"{stem}.json", json.dumps(doc, indent=1) + "\n")
    update_provenance(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
