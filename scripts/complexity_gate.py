#!/usr/bin/env python3
"""
Cyclomatic complexity (CC), maintainability index (MI) and cognitive
complexity regression gate.

Uses `rust-code-analysis-cli` (Mozilla's radon-equivalent for Rust; install
via `cargo install rust-code-analysis-cli`) to compute real, per-function
complexity metrics and compares them against a checked-in baseline
(scripts/complexity_baseline.json).

WHY REGRESSION-TRACKING, NOT AN ABSOLUTE THRESHOLD:
This repo's own Cargo.toml deliberately allow-lists `clippy::too_many_arguments`
specifically for numerical kernels whose argument lists mirror the physics
(e.g. mol/basis/operator/bounds/config in ff_polar.rs) -- the same reasoning
applies to complexity metrics. Several SCF/RPA and integral kernels are legitimately
complex iterative numerical code, already covered by
regression tests, and are explicitly NOT a target for mechanical splitting
(see docs/performance.md and the 2026-07-19 cyclomatic-complexity sweep that
split crates/ferric-cli/src/main.rs's CC=289 dispatch function but left these
untouched). An absolute CC/MI threshold would either have to be set so high
it catches nothing, or would immediately fail the gate on already-accepted,
validated code.

Instead: this gate fails only when a function's CC or MI gets WORSE than the
baseline snapshot by more than a small tolerance (a few points of noise from
metric-computation nondeterminism/tool-version drift is expected and
tolerated), OR when a genuinely NEW function appears with complexity far
above the codebase's own historical worst-case (a generous ceiling, not a
strict one -- see NEW_FUNCTION_CC_CEILING below). This catches organic
accretion (a new giant dispatch function, or an existing one growing worse
over time) without re-litigating decisions already made about existing code.

COGNITIVE COMPLEXITY:
Cyclomatic complexity counts the paths through a function. Cognitive
complexity also charges more for each level of nesting, so it is closer to how
hard the function is to read. The same scan reports it; a function's score
includes its closures and nested functions. Scores are kept in a separate file,
scripts/cognitive_baseline.json, one entry per named function:
  * a recorded function may not rise by more than COGNITIVE_TOLERANCE;
  * any other function may not score above COGNITIVE_CEILING, unless
    the file's "exempt" table lists it with a reason, or it is a recorded
    function that moved (same name, no worse) or was renamed (same score).

Usage:
  python3 scripts/complexity_gate.py                  # check against baseline
  python3 scripts/complexity_gate.py --diff-base REF  # check against commit REF
  python3 scripts/complexity_gate.py --update-baseline # regenerate the baseline
                                                        # (only after a deliberate,
                                                        # reviewed complexity change --
                                                        # e.g. this session's main.rs split)
  python3 scripts/complexity_gate.py --update-cognitive-baseline
                                                        # rewrite only the cognitive file;
                                                        # refuses a new function above the
                                                        # ceiling that has no exemption

--diff-base REF measures the tree at commit REF (via `git archive`) instead of
reading the baseline file, so the report lists exactly the functions whose
complexity changed between REF and the working tree (cognitive scores too). Against the merge-base
with origin/main this shows a lane its own regressions and none of the
functions main grew meanwhile (those are the "re-baseline: entries main grew"
commits). It never writes the baseline.

Exit code: 0 = no regression, 1 = regression found, 2 = tool not installed
(soft-skip; see ci-gate.sh's handling).
"""

import json
import re
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASELINE_PATH = os.path.join(ROOT, "scripts", "complexity_baseline.json")
COGNITIVE_PATH = os.path.join(ROOT, "scripts", "cognitive_baseline.json")
CRATES_DIR = os.path.join(ROOT, "crates")

# Regression tolerance: baseline metrics are re-measured per-run (not
# byte-identical across tool versions/platforms), so a delta this small is
# noise, not a real regression.
CC_TOLERANCE = 3
MI_TOLERANCE = 5.0  # mi_original units are large-magnitude and coarse

# A brand-new function (not in baseline) is only flagged if its CC exceeds
# this ceiling -- deliberately set ABOVE the current worst-case numerical
# kernel (solve_rhf, CC=134) so it doesn't re-litigate already-accepted
# code, but still catches genuinely new dispatch-sprawl before it grows to
# main()'s old CC=289.
NEW_FUNCTION_CC_CEILING = 150

# Cognitive complexity: the ceiling for a function not yet recorded, and how far
# a recorded one may rise.
COGNITIVE_CEILING = 25
COGNITIVE_TOLERANCE = 3

# Paths excluded from the scan -- tests/examples/build scripts are not
# production code paths this gate cares about.
EXCLUDE_GLOBS = ["**/target/**", "**/tests/**", "**/examples/**", "**/build.rs"]


def check_tool_available():
    if shutil.which("rust-code-analysis-cli") is None:
        print(
            "complexity_gate.py: rust-code-analysis-cli not installed -- "
            "skipping (install via `cargo install rust-code-analysis-cli` "
            "to enable this check locally). This is a soft-skip, not a "
            "gate failure.",
            file=sys.stderr,
        )
        sys.exit(2)


def scan(root: str | None = None) -> dict:
    """Run rust-code-analysis-cli over <root>/crates/, return
    {qualified_name: {cc, mi, cog, path, name, line}} with repo-relative keys."""
    root = root or ROOT
    crates_dir = os.path.join(root, "crates")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "rust-code-analysis-cli",
            "-p",
            crates_dir,
            "-m",
            "-O",
            "json",
            "-I",
            "**/*.rs",
            "-o",
            tmp,
        ]
        for g in EXCLUDE_GLOBS:
            cmd += ["-X", g]
        subprocess.run(cmd, check=True, capture_output=True)

        results = {}
        for dirpath, _dirs, files in os.walk(tmp):
            for fname in files:
                if not fname.endswith(".json"):
                    continue
                fpath = os.path.join(dirpath, fname)
                try:
                    with open(fpath) as fh:
                        data = json.load(fh)
                except (json.JSONDecodeError, OSError):
                    continue
                # Recover the real source path relative to the REPO ROOT.
                #
                # rust-code-analysis-cli mirrors each input's ABSOLUTE path
                # into the output tree, so relpath(fpath, tmp) yields
                # "home/matt/qc/ferric/crates/..." -- the absolute path minus
                # its leading slash, not a repo-relative one. Baselining that
                # pins the keys to ONE checkout directory: every git worktree
                # then reports every function as NEW, and the gate fails on
                # changes that touch no Rust at all (a .config/nextest.toml
                # edit hit exactly this). Strip the repo root so the keys are
                # portable across worktrees and machines.
                rel = os.path.relpath(fpath, tmp).removesuffix(".json")
                root_key = os.path.relpath(root, "/")
                if rel.startswith(root_key + os.sep):
                    rel = rel[len(root_key) + 1 :]

                # Key by STABLE identity, never by line number: the file, the
                # chain of enclosing named scopes (mod/impl/trait/fn), the
                # name, and an ordinal among same-named siblings in source
                # order (closures are `<anonymous>` and usually need it).
                #
                # Keys used to be `name@start_line`. Any edit that shifted
                # lines renamed every key below it in that file, so every PR
                # rewrote large parts of the baseline, any two PRs touching a
                # shared file (ferric-python/src/lib.rs, rhf.rs) conflicted on
                # it, and a closure landing on another closure's old line was
                # compared against the WRONG function (spurious "MI
                # regression: <anonymous>" reports). With stable keys a PR's
                # baseline diff is exactly the functions it changed.
                def walk(node, scope):
                    counts = {}
                    for child in node.get("spaces", []):
                        kind = child.get("kind")
                        name = child.get("name") or "<anonymous>"
                        if kind == "function":
                            k = counts.get(name, 0)
                            counts[name] = k + 1
                            label = name if k == 0 else f"{name}#{k}"
                            metrics = child.get("metrics", {})
                            cc = metrics.get("cyclomatic", {}).get("sum")
                            mi = metrics.get("mi", {}).get("mi_original")
                            cog = metrics.get("cognitive", {}).get("sum")
                            qualified = "::".join([rel, *scope, label])
                            if cc is not None:
                                results[qualified] = {
                                    "cc": cc,
                                    "mi": mi,
                                    "cog": None if cog is None else int(cog),
                                    "path": rel,
                                    "name": name,
                                    "line": child.get("start_line"),
                                }
                            walk(child, [*scope, label])
                        elif kind in ("unit",):
                            walk(child, scope)
                        else:
                            # mod / impl / trait / struct scopes: named
                            # containers contribute to the path so two
                            # `fn new` in different impls stay distinct.
                            k = counts.get(("scope", kind, name), 0)
                            counts[("scope", kind, name)] = k + 1
                            label = f"{kind}:{name}" if k == 0 else f"{kind}:{name}#{k}"
                            walk(child, [*scope, label])

                walk(data, [])
        return results


def _base_label(label: str) -> str:
    return re.sub(r"#\d+$", "", label)


def _sibling_groups(keys) -> dict:
    """(parent path, base name) -> set of ordinal labels, at every key level."""
    groups: dict = {}
    for key in keys:
        segs = key.split("::")
        for i in range(1, len(segs)):
            g = (tuple(segs[:i]), _base_label(segs[i]))
            groups.setdefault(g, set()).add(segs[i])
    return groups


def reshaped_keys(current_keys, baseline_keys) -> set:
    """Current keys whose ordinal-based identity is not trustworthy.

    Same-named siblings (closures, repeated names) are told apart by source
    order (`name`, `name#1`, ...). If a group gains or loses a member, every
    later member's ordinal shifts, so matching by key would compare a function
    with a DIFFERENT sibling's baseline. A key is reshaped when any of its
    levels belongs to a sibling group whose size differs from the baseline's;
    such keys are held to the new-function ceiling instead of a 1:1 match.
    """
    cur = _sibling_groups(current_keys)
    base = _sibling_groups(baseline_keys)
    out = set()
    for key in current_keys:
        segs = key.split("::")
        for i in range(1, len(segs)):
            g = (tuple(segs[:i]), _base_label(segs[i]))
            n_cur, n_base = len(cur[g]), len(base.get(g, ()))
            # 0<->1 is a plain new/removed function, not a reshape.
            if n_cur != n_base and max(n_cur, n_base) > 1:
                out.add(key)
                break
    return out


def compare(current: dict, baseline: dict):
    """(CC/MI regressions, new over-ceiling functions, reshaped keys) of
    `current` against `baseline` ({key: {cc, mi}})."""
    regressions = []
    new_functions = []

    reshaped = reshaped_keys(current, baseline)
    for qualified, cur in current.items():
        if qualified in baseline and qualified not in reshaped:
            base = baseline[qualified]
            cc_delta = cur["cc"] - base["cc"]
            if cc_delta > CC_TOLERANCE:
                regressions.append(
                    f"  CC regression: {cur['path']}:{cur['line']} {cur['name']} "
                    f"-- CC {base['cc']:.0f} -> {cur['cc']:.0f} (+{cc_delta:.0f})"
                )
            if base.get("mi") is not None and cur.get("mi") is not None:
                mi_delta = base["mi"] - cur["mi"]  # MI dropping = worse
                if mi_delta > MI_TOLERANCE:
                    regressions.append(
                        f"  MI regression: {cur['path']}:{cur['line']} {cur['name']} "
                        f"-- MI {base['mi']:.1f} -> {cur['mi']:.1f} (-{mi_delta:.1f})"
                    )
        else:
            if cur["cc"] > NEW_FUNCTION_CC_CEILING:
                new_functions.append(
                    f"  NEW high-complexity function: {cur['path']}:{cur['line']} "
                    f"{cur['name']} -- CC={cur['cc']:.0f} (ceiling {NEW_FUNCTION_CC_CEILING})"
                )

    return regressions, new_functions, reshaped


def cognitive_scores(current: dict) -> dict:
    """The named functions of a scan. A closure has no entry of its own: its
    score is already part of the function around it."""
    named = {k: v for k, v in current.items() if v["name"] != "<anonymous>"}
    missing = [k for k, v in named.items() if v["cog"] is None]
    if missing:
        raise SystemExit(
            f"complexity_gate.py: no cognitive score for {missing[0]} -- "
            "use rust-code-analysis-cli 0.0.25"
        )
    return named


def compare_cognitive(current: dict, baseline: dict, exempt: dict):
    """(worsened, new over the ceiling) of `current` against `baseline`
    ({key: score}). Each item is (key, old score or None, old key or None)."""
    named = cognitive_scores(current)
    reshaped = reshaped_keys(named, baseline)
    matched = {k for k in named if k in baseline and k not in reshaped}
    worse = [
        (k, baseline[k], k)
        for k in sorted(matched)
        if named[k]["cog"] > baseline[k] + COGNITIVE_TOLERANCE
    ]

    # A function above the ceiling under an unrecorded key may be a moved or
    # renamed one. Each recorded entry that lost its function covers one.
    gone = {
        k: v for k, v in baseline.items() if k not in matched and v > COGNITIVE_CEILING
    }
    pending = [
        k
        for k in sorted(named)
        if k not in matched and k not in exempt and named[k]["cog"] > COGNITIVE_CEILING
    ]

    def take(wanted, fits):
        for key in list(pending):
            name, score = named[key]["name"], named[key]["cog"]
            donors = [
                d for d, old in gone.items() if wanted(d, name) and fits(score, old)
            ]
            if donors:
                del gone[min(donors, key=lambda d: (d != key, abs(gone[d] - score), d))]
                pending.remove(key)

    def same_name(donor, name):
        return _base_label(donor.split("::")[-1]) == name

    take(same_name, lambda score, old: score == old)  # moved, unchanged
    take(same_name, lambda score, old: score <= old + COGNITIVE_TOLERANCE)  # moved
    take(lambda donor, name: True, lambda score, old: score == old)  # renamed

    over = []
    for key in pending:
        donors = [d for d in gone if same_name(d, named[key]["name"])]
        old_key = min(donors) if donors else None
        over.append((key, gone.pop(old_key) if old_key else None, old_key))
    return worse, over


def cognitive_report(current: dict, worse: list, over: list) -> list:
    lines = []
    for key, old, _ in worse:
        v = current[key]
        lines.append(
            f"  Cognitive regression: {v['path']}:{v['line']} {v['name']} "
            f"-- {old} -> {v['cog']} (+{v['cog'] - old})"
        )
    for key, old, old_key in over:
        v = current[key]
        was = (
            f"{old} -> {v['cog']} (was in {old_key.split('::')[0]})"
            if old_key
            else f"new, {v['cog']}"
        )
        lines.append(
            f"  NEW function above cognitive ceiling {COGNITIVE_CEILING}: "
            f"{v['path']}:{v['line']} {v['name']} -- {was}\n"
            f"      exemption key: {key}"
        )
    if lines:
        lines += [
            "",
            "What to do: reduce nesting (return early, `continue`, `?`) or move a "
            "block into a named function.",
            "If the score is deliberate: for a function that got worse, run "
            "python3 scripts/complexity_gate.py --update-cognitive-baseline and "
            "commit scripts/cognitive_baseline.json. For a new function, first add "
            'its exemption key to "exempt" in that file with the reason, as '
            '"<key>": "<why>".',
        ]
    return lines


def load_cognitive():
    """The cognitive baseline file, or None when there is none."""
    if not os.path.exists(COGNITIVE_PATH):
        return None
    with open(COGNITIVE_PATH) as fh:
        data = json.load(fh)
    scores = {
        f"{path}::{rest}": score
        for path, entries in data["scores"].items()
        for rest, score in entries.items()
    }
    return {"scores": scores, "exempt": data.get("exempt", {})}


def write_cognitive(current: dict, exempt: dict) -> int:
    named = cognitive_scores(current)
    scores: dict = {}
    for key, v in named.items():
        path, rest = key.split("::", 1)
        scores.setdefault(path, {})[rest] = v["cog"]
    data = {"exempt": {k: r for k, r in exempt.items() if k in named}, "scores": scores}
    with open(COGNITIVE_PATH, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return len(named)


def unexplained(exempt: dict) -> list:
    return [
        f"  Exemption without a reason: {key}"
        for key, reason in sorted(exempt.items())
        if not str(reason).strip()
    ]


def update_cognitive(current: dict) -> int:
    """Record the current scores. A new function above the ceiling needs an
    exemption first; the first recording takes the tree as it is."""
    old = load_cognitive()
    exempt = old["exempt"] if old else {}
    if old:
        _, over = compare_cognitive(current, old["scores"], exempt)
        problems = cognitive_report(current, [], over) + unexplained(exempt)
        if problems:
            print("complexity_gate.py: FAIL -- cognitive baseline not written")
            print("\n".join(problems))
            return 1
    n = write_cognitive(current, exempt)
    print(
        f"complexity_gate.py: cognitive baseline updated -> {COGNITIVE_PATH} "
        f"({n} functions)"
    )
    return 0


def check_cognitive(current: dict) -> int:
    base = load_cognitive()
    if base is None:
        print(
            f"complexity_gate.py: FAIL -- no cognitive baseline at {COGNITIVE_PATH} "
            "(create it with --update-cognitive-baseline)"
        )
        return 1
    worse, over = compare_cognitive(current, base["scores"], base["exempt"])
    lines = cognitive_report(current, worse, over) + unexplained(base["exempt"])
    if lines:
        print("complexity_gate.py: FAIL -- cognitive complexity")
        print("\n".join(lines))
        return 1
    print(
        f"complexity_gate.py: PASS -- cognitive complexity of "
        f"{len(cognitive_scores(current))} named functions"
    )
    return 0


def scan_ref(ref: str) -> dict:
    """Scan the crates/ tree of commit `ref` (extracted with git archive)."""
    with tempfile.TemporaryDirectory() as src:
        archive = subprocess.run(
            ["git", "-C", ROOT, "archive", "--format=tar", ref, "crates"],
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", src], input=archive, check=True)
        return scan(os.path.realpath(src))


def diff_base(ref: str) -> int:
    """Per-function regressions between commit `ref` and the working tree."""
    current = scan()
    base = scan_ref(ref)
    regressions, new_functions, _ = compare(current, base)
    # The working tree's exemptions apply; the old scores come from `ref`.
    recorded = load_cognitive()
    worse, over = compare_cognitive(
        current,
        {k: v["cog"] for k, v in cognitive_scores(base).items()},
        recorded["exempt"] if recorded else {},
    )
    cognitive = cognitive_report(current, worse, over)
    changed = sum(
        1
        for k, v in current.items()
        if k in base and (v["cc"] != base[k]["cc"] or v["mi"] != base[k]["mi"])
    )
    print(
        f"complexity_gate.py: {len(current)} functions now, {len(base)} at {ref}; "
        f"{changed} changed metrics, {len(set(current) - set(base))} new, "
        f"{len(set(base) - set(current))} gone"
    )
    if regressions or new_functions or cognitive:
        print(f"complexity_gate.py: FAIL -- regression(s) since {ref}")
        for line in regressions + new_functions + cognitive:
            print(line)
        return 1
    print(f"complexity_gate.py: PASS -- no regression since {ref}")
    return 0


def main():
    global ROOT, BASELINE_PATH, COGNITIVE_PATH
    update = "--update-baseline" in sys.argv
    check_tool_available()
    if "--root" in sys.argv:  # another checkout (the script's tests use it)
        ROOT = os.path.realpath(sys.argv[sys.argv.index("--root") + 1])
        BASELINE_PATH = os.path.join(ROOT, "scripts", "complexity_baseline.json")
        COGNITIVE_PATH = os.path.join(ROOT, "scripts", "cognitive_baseline.json")
    if "--diff-base" in sys.argv:
        i = sys.argv.index("--diff-base")
        if i + 1 >= len(sys.argv):
            print("complexity_gate.py: --diff-base needs a REF", file=sys.stderr)
            return 1
        return diff_base(sys.argv[i + 1])

    current = scan()

    if "--update-cognitive-baseline" in sys.argv:
        return update_cognitive(current)

    if update:
        # Store a stable, sorted, minimal snapshot -- diffable in review.
        snapshot = {
            k: {"cc": v["cc"], "mi": v["mi"]} for k, v in sorted(current.items())
        }
        with open(BASELINE_PATH, "w") as fh:
            json.dump(snapshot, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(
            f"complexity_gate.py: baseline updated -> {BASELINE_PATH} ({len(snapshot)} functions)"
        )
        return 0

    if not os.path.exists(BASELINE_PATH):
        print(
            f"complexity_gate.py: no baseline at {BASELINE_PATH} -- "
            "run with --update-baseline first (after review). Soft-skip.",
            file=sys.stderr,
        )
        return 2

    with open(BASELINE_PATH) as fh:
        baseline = json.load(fh)

    regressions, new_functions, reshaped = compare(current, baseline)

    if regressions or new_functions:
        print("complexity_gate.py: FAIL -- complexity regression(s) found")
        for line in regressions:
            print(line)
        for line in new_functions:
            print(line)
        print()
        print(
            "To see only what THIS branch changed (not functions main grew), run: "
            'python3 scripts/complexity_gate.py --diff-base "$(git merge-base HEAD origin/main)"'
        )
        print(
            "If this is a deliberate, reviewed change (e.g. a function "
            "genuinely needed to grow, or you just did a real refactor that "
            "changes the shape), regenerate the baseline: "
            "python3 scripts/complexity_gate.py --update-baseline -- and "
            "commit the updated scripts/complexity_baseline.json alongside "
            "your change so the regression is visible in review, not silent."
        )
        print()
        check_cognitive(current)
        return 1

    note = (
        f" ({len(reshaped)} in reshaped sibling groups held to the new-function ceiling)"
        if reshaped
        else ""
    )
    print(
        f"complexity_gate.py: PASS -- {len(current)} functions checked, "
        f"no regressions vs baseline{note}"
    )
    return check_cognitive(current)


if __name__ == "__main__":
    sys.exit(main())
