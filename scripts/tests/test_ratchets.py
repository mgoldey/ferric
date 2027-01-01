"""The ratchets name the sites a branch added, not just per-crate counts.

* too_many_arguments_ratchet.py: over-baseline failures list the allows added
  since the merge-base (file:line, fn); --diff-base REF lists them and fails
  when a crate grew since REF.
* complexity_gate.py --diff-base REF: per-function regressions against the
  tree at REF (needs rust-code-analysis-cli; skipped without it).
* complexity_gate.py: cognitive complexity fails a new function above the
  ceiling and a recorded one that got worse, and follows moves and renames.
* thread_count_ratchet.py: reads of the thread count and unordered parallel
  reductions are found in code only, and a file's count can only fall; the
  same for reads of free memory.
* No library source installs the process memory pool: a unit test that does
  refuses the tests running beside it.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
RATCHET = SCRIPTS / "too_many_arguments_ratchet.py"
COMPLEXITY = SCRIPTS / "complexity_gate.py"
THREADS = SCRIPTS / "thread_count_ratchet.py"
ALLOW = "#[allow(clippy::too_many_arguments)]\n"


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "scripts").mkdir(parents=True)
    (r / "crates/a/src").mkdir(parents=True)
    (r / "Cargo.toml").write_text("[workspace.lints.clippy]\n")
    (r / "crates/a/src/lib.rs").write_text(ALLOW + "fn f() {}\n")
    git(tmp_path, "init", "-q", "-b", "main", str(r))
    for k, v in (
        ("user.email", "t@example.com"),
        ("user.name", "t"),
        ("commit.gpgsign", "false"),
    ):
        git(r, "config", k, v)
    subprocess.run(
        [sys.executable, str(RATCHET), "--root", str(r), "--update-baseline"],
        check=True,
        capture_output=True,
    )
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "base")
    git(r, "checkout", "-q", "-b", "lane")
    # A lane moves f down two lines (not new) and adds g (new).
    (r / "crates/a/src/lib.rs").write_text(
        "\n\n" + ALLOW + "fn f() {}\n" + ALLOW + "fn g() {}\n"
    )
    git(r, "commit", "-qam", "lane: add g")
    return r


def ratchet(repo, *args):
    return subprocess.run(
        [sys.executable, str(RATCHET), "--root", str(repo), *args],
        capture_output=True,
        text=True,
    )


def test_over_baseline_failure_lists_the_new_site_since_the_merge_base(repo):
    r = ratchet(repo, "--base-ref", "main")
    assert r.returncode == 1
    assert "a: 2 #[allow(clippy::too_many_arguments)] > baseline 1" in r.stdout
    assert "crates/a/src/lib.rs:5 fn g" in r.stdout
    assert "fn f" not in r.stdout  # moved, not added


def test_diff_base_lists_added_sites_with_their_commit_and_fails(repo):
    r = ratchet(repo, "--diff-base", "main", "--blame")
    assert r.returncode == 1, r.stdout
    assert "a: 1 -> 2" in r.stdout
    assert "1 allow(s) added and 0 removed" in r.stdout
    assert "crates/a/src/lib.rs:5 fn g" in r.stdout and "lane: add g" in r.stdout


def test_diff_base_passes_when_nothing_grew(repo):
    r = ratchet(repo, "--diff-base", "HEAD")
    assert r.returncode == 0, r.stdout
    assert "(none added)" in r.stdout


@pytest.mark.skipif(
    shutil.which("rust-code-analysis-cli") is None,
    reason="needs rust-code-analysis-cli",
)
def test_complexity_diff_base_reports_the_function_that_grew(repo):
    lib = repo / "crates/a/src/lib.rs"
    branches = "".join(f"    if x == {i} {{ return {i}; }}\n" for i in range(8))
    lib.write_text("pub fn h(x: i32) -> i32 {\n    x\n}\n")
    git(repo, "commit", "-qam", "h simple")
    lib.write_text(f"pub fn h(x: i32) -> i32 {{\n{branches}    x\n}}\n")
    r = subprocess.run(
        [sys.executable, str(COMPLEXITY), "--root", str(repo), "--diff-base", "HEAD"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1, r.stdout + r.stderr
    assert "Cognitive regression: crates/a/src/lib.rs:1 h -- 0 -> 8" in r.stdout
    assert "CC regression: crates/a/src/lib.rs:1 h" in r.stdout
    git(repo, "commit", "-qam", "h grew")
    r = subprocess.run(
        [sys.executable, str(COMPLEXITY), "--root", str(repo), "--diff-base", "HEAD"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def nested(name, depth):
    """A function whose cognitive score is depth * (depth + 1) / 2."""
    opens = "".join(f"if x > {i} {{ " for i in range(depth))
    return f"pub fn {name}(x: i32) {{ {opens}{'}' * depth} }}\n"


@pytest.fixture
def gate(tmp_path):
    """Write the sources of crate a, run the gate on them."""
    if shutil.which("rust-code-analysis-cli") is None:
        pytest.skip("needs rust-code-analysis-cli")
    src = tmp_path / "crates/a/src"
    (tmp_path / "scripts").mkdir()

    def run(files, *args):
        shutil.rmtree(src, ignore_errors=True)
        src.mkdir(parents=True)
        for name, text in files.items():
            (src / name).write_text(text)
        return subprocess.run(
            [sys.executable, str(COMPLEXITY), "--root", str(tmp_path), *args],
            capture_output=True,
            text=True,
        )

    def record(files):
        for flag in ("--update-baseline", "--update-cognitive-baseline"):
            r = run(files, flag)
            assert r.returncode == 0, r.stdout + r.stderr

    run.record = record
    run.baseline = tmp_path / "scripts/cognitive_baseline.json"
    return run


# nested(_, 6) scores 21 and nested(_, 7) scores 28, either side of the ceiling.
OLD = {"lib.rs": nested("big", 8) + nested("small", 2)}


def test_cognitive_unchanged_and_improved_pass(gate):
    gate.record(OLD)
    r = gate(OLD)
    assert r.returncode == 0, r.stdout
    assert "PASS -- cognitive complexity of 2 named functions" in r.stdout
    assert gate({"lib.rs": nested("big", 3) + nested("small", 2)}).returncode == 0


def test_cognitive_fails_a_new_function_above_the_ceiling(gate):
    gate.record(OLD)
    assert gate({**OLD, "b.rs": nested("ok", 6)}).returncode == 0
    r = gate({**OLD, "b.rs": nested("huge", 7)})
    assert r.returncode == 1, r.stdout
    assert "above cognitive ceiling 25: crates/a/src/b.rs:1 huge -- new, 28" in r.stdout
    assert "exemption key: crates/a/src/b.rs::huge" in r.stdout
    assert "What to do" in r.stdout


def test_cognitive_fails_a_function_that_got_worse(gate):
    gate.record(OLD)
    r = gate({"lib.rs": nested("big", 8) + nested("small", 4)})
    assert r.returncode == 1, r.stdout
    assert "Cognitive regression: crates/a/src/lib.rs:2 small -- 3 -> 10" in r.stdout
    assert "big" not in r.stdout.split("FAIL -- cognitive complexity")[1]


@pytest.mark.parametrize(
    "moved",
    [
        {"lib.rs": nested("small", 2), "split.rs": nested("big", 8)},
        {"lib.rs": "mod inner {\n" + nested("big", 8) + "}\n" + nested("small", 2)},
        {"lib.rs": nested("renamed", 8) + nested("small", 2)},
    ],
    ids=["moved file", "moved module", "renamed"],
)
def test_cognitive_moved_and_renamed_functions_pass(gate, moved):
    gate.record(OLD)
    r = gate(moved)
    assert r.returncode == 0, r.stdout


def test_cognitive_one_recorded_function_covers_one_copy(gate):
    gate.record(OLD)
    r = gate({**OLD, "copy.rs": nested("big", 8)})
    assert r.returncode == 1 and "crates/a/src/copy.rs:1 big -- new, 36" in r.stdout


def test_cognitive_a_function_that_left_covers_one_new_one(gate):
    gate.record(OLD)
    r = gate(
        {
            "lib.rs": nested("small", 2),
            "b.rs": nested("big", 8),
            "c.rs": nested("big", 8),
        }
    )
    assert r.returncode == 1, r.stdout
    assert r.stdout.count("NEW function above cognitive ceiling") == 1


def test_cognitive_a_moved_function_that_got_worse_fails(gate):
    gate.record(OLD)
    r = gate({"lib.rs": nested("small", 2), "split.rs": nested("big", 9)})
    assert r.returncode == 1, r.stdout
    assert "split.rs:1 big -- 36 -> 45 (was in crates/a/src/lib.rs)" in r.stdout


def test_cognitive_update_needs_a_reason_for_a_new_complex_function(gate):
    gate.record(OLD)
    new = {**OLD, "b.rs": nested("huge", 7)}
    before = gate.baseline.read_text()
    r = gate(new, "--update-cognitive-baseline")
    assert r.returncode == 1 and gate.baseline.read_text() == before

    data = json.loads(before)
    key = "crates/a/src/b.rs::huge"
    data["exempt"][key] = " "
    gate.baseline.write_text(json.dumps(data))
    assert "Exemption without a reason" in gate(new).stdout
    data["exempt"][key] = "the loops are the formula"
    gate.baseline.write_text(json.dumps(data))
    assert gate(new).returncode == 0
    assert gate(new, "--update-cognitive-baseline").returncode == 0
    assert json.loads(gate.baseline.read_text())["exempt"] == data["exempt"]


def test_cognitive_score_includes_closures_once_per_named_function(gate):
    body = nested("f", 7).replace(
        "pub fn f(x: i32) {", "pub fn f() { let _c = |x: i32| {"
    )
    r = gate(
        {"lib.rs": body.rstrip("\n")[:-1] + "}; }\n"}, "--update-cognitive-baseline"
    )
    assert r.returncode == 0, r.stdout
    scores = json.loads(gate.baseline.read_text())["scores"]
    assert list(scores["crates/a/src/lib.rs"]) == ["f"]
    assert scores["crates/a/src/lib.rs"]["f"] >= 28


READ = "let n = rayon::current_num_threads();\n"


@pytest.fixture
def tree(tmp_path):
    """Write `body` as crate a's lib.rs, allow `reads` / `reductions` /
    `memory` sites in it, and run the thread-count ratchet."""
    lib = tmp_path / "crates/a/src/lib.rs"
    lib.parent.mkdir(parents=True)
    allow = tmp_path / "scripts/thread_count_allowlist.json"
    allow.parent.mkdir()

    def run(body, *args, reads=0, reductions=0, memory=0, reason="schedule only"):
        lib.write_text(body)
        rows = {"reads": reads, "reductions": reductions, "memory": memory}
        data = {
            kind: {"crates/a/src/lib.rs": {"count": n, "class": "A", "reason": reason}}
            if n
            else {}
            for kind, n in rows.items()
        }
        allow.write_text(json.dumps(data))
        r = subprocess.run(
            [sys.executable, str(THREADS), "--root", str(tmp_path), *args],
            capture_output=True,
            text=True,
        )
        return r, json.loads(allow.read_text())

    return run


def test_thread_reads_over_the_allowed_count_fail_with_their_lines(tree):
    r, _ = tree(READ)
    assert r.returncode == 1
    assert "1 thread-count reads > 0 allowed" in r.stdout
    assert "crates/a/src/lib.rs:1" in r.stdout
    assert tree(READ, reads=1)[0].returncode == 0
    assert tree(READ * 2, reads=1)[0].returncode == 1


def test_thread_reads_in_comments_strings_and_imports_do_not_count(tree):
    body = (
        "// current_num_threads()\n/* physical_cores() */\n"
        "use ferric_core::blas_threads::physical_cores;\n"
        'let s = "current_num_threads()";\nlet c = \'"\';\n'
    )
    assert tree(body)[0].returncode == 0
    # The quote character above does not hide the code after it.
    assert tree(body + READ)[0].returncode == 1
    # A read passed as a function value counts.
    assert tree("f(rayon::current_num_threads)\n")[0].returncode == 1


def test_thread_count_update_lowers_and_never_raises(tree):
    r, _ = tree(READ, reads=2)
    assert r.returncode == 0 and "NOTE" in r.stdout
    assert tree(READ, "--strict", reads=2)[0].returncode == 1
    r, data = tree(READ, "--update", reads=2)
    assert r.returncode == 0
    assert data["reads"]["crates/a/src/lib.rs"]["count"] == 1
    r, data = tree("", "--update", reads=2)
    assert r.returncode == 0 and data["reads"] == {}
    r, data = tree(READ * 3, "--update", reads=2)
    assert r.returncode == 1
    assert data["reads"]["crates/a/src/lib.rs"]["count"] == 2


def test_thread_count_rows_need_a_reason(tree):
    r, _ = tree(READ, reads=1, reason=" ")
    assert r.returncode == 1 and "a reason" in r.stdout


@pytest.mark.parametrize(
    "read",
    [
        "memory::resolve_budget(None).bytes",
        "resolve_budget_bytes(\n    None,\n)",
        "budget_left_now(None)",
        "available_budget_now(b)",
        "pool::global_available_bytes()",
        "pool.map(MemoryPool::available_bytes)",
    ],
)
def test_a_new_free_memory_read_fails_until_it_is_listed(tree, read):
    r, _ = tree(f"let b = {read};\n")
    assert r.returncode == 1 and "1 free-memory reads > 0 allowed" in r.stdout
    assert "numeric_budget(explicit)" in r.stdout
    assert tree(f"let b = {read};\n", memory=1)[0].returncode == 0
    assert tree(f"let b = {read};\n" * 2, memory=1)[0].returncode == 1


@pytest.mark.parametrize(
    "body",
    [
        "let b = numeric_budget(None);",
        "let b = resolve_budget_bytes(cfg.memory_budget_bytes);",
        "use ferric_core::memory::pool::global_available_bytes;",
        "// resolve_budget_bytes(None)",
    ],
)
def test_the_numeric_budget_and_a_passed_budget_are_not_free_memory_reads(tree, body):
    assert tree(body + "\n")[0].returncode == 0


@pytest.mark.parametrize(
    "chain",
    [
        "x.par_iter().map(|a| a * 2.0).sum::<f64>()",
        "x.par_iter()\n    .map(|a| {\n        a.iter().sum::<f64>()\n    })\n    .sum()",
        "(0..n).into_par_iter().fold(|| 0.0, |a, b| a + b).reduce(|| 0.0, |a, b| a + b)",
        "x.par_chunks(4).map(f::<Vec<f64>>).try_reduce(|| 0.0, g)?",
    ],
)
def test_a_parallel_chain_that_reduces_is_one_site(tree, chain):
    r, _ = tree(f"let e: f64 = {chain};\n")
    assert r.returncode == 1 and "1 thread-count reductions > 0" in r.stdout
    assert tree(f"let e: f64 = {chain};\n", reductions=1)[0].returncode == 0


@pytest.mark.parametrize(
    "chain",
    [
        "x.par_iter().map(f).collect::<Vec<f64>>().iter().sum::<f64>()",
        "x.par_iter().map(|a| a.iter().sum::<f64>()).collect::<Vec<_>>()",
        "x.iter().map(f).sum::<f64>()",
        "x.par_iter_mut().for_each(|a| *a = b.iter().fold(0.0, g))",
    ],
)
def test_an_ordered_sum_is_not_a_reduction_site(tree, chain):
    assert tree(f"let e = {chain};\n")[0].returncode == 0


def test_no_library_source_installs_the_process_memory_pool():
    """Tests of one binary share the pool, and `CleanSlot` stops only the tests
    that take it. A test that needs a pool passes its own in, lives in a file of
    `tests/`, which is a process of its own, or starts one with
    `rerun_in_own_process`."""
    root = SCRIPTS.parent
    entry_points = ("crates/ferric-cli/", "crates/ferric-python/")
    owner = "crates/ferric-core/src/memory/pool.rs"
    files = [p.relative_to(root).as_posix() for p in root.glob("crates/*/src/**/*.rs")]
    assert owner in files
    found = [
        f
        for f in files
        if f != owner
        and not f.startswith(entry_points)
        and any(
            "install_global(" in test and "rerun_in_own_process()" not in test
            for test in (root / f).read_text().split("#[test]")
        )
    ]
    assert found == []
