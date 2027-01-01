#!/usr/bin/env bash
# G1 correctness CI gate (docs/perf-tasks/G1-correctness-ci-gate.md, triage #27).
#
# The local push gate. Hosted CI (.github/workflows/ci.yml) runs the full
# matrix; this script is what a push runs first on the dev box. It is meant to
# be run:
#   - by hand before a push: scripts/ci-gate.sh
#   - automatically via the pre-push hook installed by scripts/install-hooks.sh
#
# What it checks:
#   1. `cargo test` on the changed crates and their dependents (see TEST SCOPE
#      below): the default (non-`#[ignore]`) set only. It
#      runs NO tiered (`#[ignore = "tier ..."]`) and NO `validation:` test;
#      CI runs those (ci.yml test-shard tiers, nightly slow-tests, weekly
#      validation). Unlike CI's nextest (one process per test), cargo test
#      runs a binary's tests as threads of one process, so tests that install
#      the process-wide memory pool can race here and not in CI. For the
#      cross-lane anchors (pool tests serialised, tiered and validation
#      anchors included) run scripts/integration-tier.sh.
#   2. `cargo clippy --all-targets` warnings on the CHANGED crates (see CLIPPY
#      SCOPE below), filtered against the SAME allow-list encoded in root Cargo.toml's [workspace.lints] block
#      (every member crate opts in via `[lints] workspace = true`). Because
#      the allow-list already lives in Cargo.toml, `cargo clippy` itself won't
#      emit allow-listed lints in the first place -- this script's clippy step
#      is mostly a safety net (e.g. for anyone who runs clippy with
#      --cap-lints or otherwise bypasses the workspace lints table) and a
#      place to fail loudly with a clear message if anything DOES fire.
#   1b. `cargo fmt --all --check` on the whole workspace, in every tier (the
#      lint tier included). It compiles nothing and takes no cargo lock.
#
# Exit code: 0 = clean, 1 = a real failure (test or clippy), a step that timed
# out while holding the cargo lock (see LOAD AWARENESS below), OR a step that
# never got the lock at all and did not run -- read the final RESULT lines to
# tell which.
#
# Env overrides:
#   CI_GATE_TIMEOUT_SECS   per-step timeout (default 1800 = 30 min; a cold
#                          build can take ~29 min per docs/performance.md, so
#                          this assumes a warm/incremental build -- see
#                          scripts/README.md for what to do on a cold-cache OR
#                          heavily-contended box).
#   CI_GATE_LOCK_WAIT_SECS how long a step may QUEUE for /tmp/ferric-cargo.lock
#                          before giving up WITHOUT running (default 14400).
#                          Separate from the timeout above, which starts only
#                          once the lock is held.
#   CI_GATE_JOBS           cargo -j value (default: nproc, capped at 8 to
#                          leave headroom on a shared box).
#   CI_GATE_SKIP_CLIPPY=1  skip the clippy step (test-only gate).
#   CI_GATE_CLIPPY_WORKSPACE=1  lint the whole workspace instead of the changed
#                          crates (see CLIPPY SCOPE below). CI_GATE_TIER=full
#                          does the same, with or without the pre-push hook.
#   CI_GATE_TESTS_WORKSPACE=1  test the whole workspace instead of the changed
#                          crates and their dependents (see TEST SCOPE below).
#                          CI_GATE_TIER=full does the same.
#   CI_GATE_SKIP_TESTS=1   skip the test step (clippy-only gate).
#   CI_GATE_SKIP_FMT=1     skip the rustfmt check.
#   CI_GATE_SKIP_COMPLEXITY=1  skip the complexity-regression step.
#   CI_GATE_SKIP_PYTEST=1  skip the (soft) Python-binding pytest step.
#   CI_GATE_SKIP_DOCS=1    skip the rustdoc step.
#   CI_GATE_FAST=1         defer the slow integration test binaries (the SLOW
#                          list of scripts/ci-shard-plan.sh). Set by the pre-push hook so a
#                          push is not blocked on them. Every test:
#                          CI_GATE_TIER=full scripts/ci-gate.sh
#                          The deferred binaries are listed on every fast run
#                          along with the command to run them.
#
# TEST SCOPE: the test step runs the packages changed since
# merge-base(origin/main, HEAD), working tree included, plus every workspace
# package that depends on one of them. A changed file outside the packages
# (testdata/, examples/, scripts/) counts for the packages whose sources read it.
# scripts/ci_test_scope.py --gate makes the choice, the one CI's tiered tests
# use, and the gate prints it. Anything uncertain (no base, Cargo.toml,
# Cargo.lock, .cargo/, a failed selector) tests the workspace. Not seen: a test
# that walks a directory it never names. CI runs every default test regardless.
#
# CLIPPY SCOPE: the clippy step reports only on the crates changed since
# merge-base(origin/main, HEAD), working tree included, using
# `-p <crate>... --all-targets`. scripts/ci_gate_clippy_scope.py makes the choice
# and the gate summary prints it:
#   - crates: the packages owning the changed files. Cargo also lints their
#     workspace dependencies, and the gate drops those messages by manifest_path,
#     counting them on one line. So a warning fails the gate only in a printed
#     crate, but a hard error in a dependency (a deny-level lint included) still
#     fails it. NOT --no-deps: clippy's lint pass depends on CARGO_PRIMARY_PACKAGE,
#     which is not in cargo's fingerprint. A crate first built as a dependency
#     under --no-deps stays Fresh when later selected, so its lib unit is not
#     linted. --all-targets still lints the lib-test unit, which leaves code under
#     cfg(not(test)) and crates with no lib tests exposed (reproduced on a toy
#     workspace, pinned by test_ci_gate_clippy_scope.py).
#   - none: no changed file is a compile input (docs, scripts). Clippy does not run.
#   - workspace (reason): the answer was uncertain, so the old full lint runs: the
#     base is unknown, cargo metadata failed, or a compile input outside the
#     packages changed (Cargo.toml, Cargo.lock, .cargo/, clippy.toml,
#     rust-toolchain, pyproject.toml, a deleted Cargo.toml, a deleted testdata
#     file, a testdata .rs file, or any path not listed as neutral in that script).
#     CI_GATE_CLIPPY_WORKSPACE=1 or CI_GATE_TIER=full forces this.
# DROPPED COVERAGE: dependents of a changed crate are neither linted nor, by this
# step, type-checked. A public API change that breaks a dependent's code, tests
# or benches passes this step; so does a new lint in a dependent. Two less obvious
# cases of the same thing:
#   - a proc-macro change lints only the macro crate, not its expansions in the
#     crates that use it;
#   - a test file shared by #[path] counts as a dependent: a change to it lints the
#     crate that owns the file, not another crate that includes it (for example
#     benchmarks/harness/examples/cosx_mixed_error_map.rs).
# CI's lint job still runs `cargo clippy --workspace --all-targets --locked --
# -D warnings` on pushes to main and on PRs into main. A PR stacked on another
# branch gets that only once it targets main, and a branch with no PR gets no CI
# at all. The optional CI_GATE_GPU=1 clippy stays workspace-wide.
# COST: `-p` resolves features for that selection, not the whole workspace, so
# external crates (ndarray's rayon/blas features, say) can rebuild once for each
# distinct scope, in place of the unified build a workspace run shares.
#
# Step 3, complexity regression (scripts/complexity_gate.py): tracks
# cyclomatic complexity (CC) and maintainability index (MI) per function via
# `rust-code-analysis-cli` (install: `cargo install rust-code-analysis-cli`)
# against a checked-in baseline (scripts/complexity_baseline.json). This is
# NOT an absolute threshold -- several SCF/RPA numerical kernels are already
# legitimately complex (CC 100-134) and explicitly out of scope for
# splitting, same reasoning as the allow-list above. The
# gate only fails on a REGRESSION (a function getting worse vs. baseline, or
# a brand-new function appearing above a generous ceiling) -- see the
# script's own doc comment for the full rationale. The same run checks
# cognitive complexity against scripts/cognitive_baseline.json, where an
# unrecorded function does have a ceiling (25). Soft-skips (does not fail
# the gate) if rust-code-analysis-cli isn't installed, since it's a
# machine-local dev tool, not a workspace dependency.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TIMEOUT_SECS="${CI_GATE_TIMEOUT_SECS:-1800}"
NPROC="$(nproc 2>/dev/null || echo 4)"
DEFAULT_JOBS=$(( NPROC < 8 ? NPROC : 8 ))
JOBS="${CI_GATE_JOBS:-$DEFAULT_JOBS}"
LOCK_FILE="/tmp/ferric-cargo.lock"
LOCK_WAIT_SECS="${CI_GATE_LOCK_WAIT_SECS:-14400}"
# flock's exit status when the -w wait expires. Its default is 1, which is
# indistinguishable from a failed build; 75 is EX_TEMPFAIL (cargo fails with 101).
LOCK_WAIT_EXPIRED_RC=75

# ---- fast tier ----------------------------------------------------------
# The deferred binaries are the SLOW list of scripts/ci-shard-plan.sh, the ONE
# copy CI's build-tests, test-shard and slow-tests jobs read too (they had
# drifted: 12 here vs 19 there by 2026-12-05). Deferred, not shrunk: these
# are real assertion-carrying tests (screening is inert on small molecules,
# so the large sizes are what make the exactness anchors meaningful); CI's
# nightly slow-tests job runs every one. Per-binary timings that justified
# each entry are in git history (`git log -S SLOW_BINARIES -- scripts/`).
# Unit tests are never deferred: they are the broad correctness net.
mapfile -t CI_GATE_SLOW_TESTS < <("$REPO_ROOT/scripts/ci-shard-plan.sh" slow-names)
if (( ${#CI_GATE_SLOW_TESTS[@]} == 0 )); then
    echo "ci-gate: scripts/ci-shard-plan.sh slow-names returned nothing" >&2
    exit 1
fi
CI_GATE_FAST="${CI_GATE_FAST:-0}"
[[ "${CI_GATE_TIER:-}" == "full" ]] && CI_GATE_FAST=0  # full defers nothing

# Fast-tier target selection is DERIVED, not hand-listed: for each crate that
# owns a deferred binary, run --lib plus every tests/*.rs target EXCEPT the
# deferred ones. Hand-listing 47 of ferric-scf's 50 targets would silently drop
# any newly-added test from the gate, so the list is computed at run time from
# what is actually on disk.
ci_gate_fast_targets() {
    # NB: assign `crate` on its own line -- a single `local a="$1" b="$a"`
    # statement expands $a BEFORE the assignment lands, yielding an empty
    # `-p ` and a cargo SPEC error.
    local crate="$1"
    local f base spec="-p $crate --lib"
    for f in "$REPO_ROOT/crates/$crate/tests/"*.rs; do
        [[ -e "$f" ]] || continue
        base="$(basename "$f" .rs)"
        local skip=0 t
        for t in "${CI_GATE_SLOW_TESTS[@]}"; do
            [[ "$base" == "$t" ]] && { skip=1; break; }
        done
        (( skip )) || spec="$spec --test $base"
    done
    printf '%s' "$spec"
}

# Crates owning at least one deferred binary (derived from CI_GATE_SLOW_TESTS
# by locating each name under crates/*/tests/).
ci_gate_fast_crates() {
    local t f
    for t in "${CI_GATE_SLOW_TESTS[@]}"; do
        for f in "$REPO_ROOT"/crates/*/tests/"$t".rs; do
            [[ -e "$f" ]] && basename "$(dirname "$(dirname "$f")")"
        done
    done | sort -u
}

# ---- load awareness ---------------------------------------------------
# Per the brief: a correctness failure (test/clippy) is load-INDEPENDENT --
# a test either passes or fails regardless of box speed -- so the real risk
# here is a hook that TIMES OUT under heavy contention and gets misread as
# "the gate is broken" instead of "the box was busy." We record load at
# start and annotate every exit path with it so a contended run is
# distinguishable from a real correctness issue.
LOAD1="$(awk '{print $1}' /proc/loadavg 2>/dev/null || echo "unknown")"
HALF_NPROC=$(awk -v n="$NPROC" 'BEGIN{printf "%.2f", n/2}')
CONTENDED=0
if [[ "$LOAD1" != "unknown" ]] && awk -v l="$LOAD1" -v h="$HALF_NPROC" 'BEGIN{exit !(l>h)}'; then
    CONTENDED=1
fi

echo "== ferric correctness gate =="
echo "   repo:        $REPO_ROOT"
echo "   nproc:       $NPROC (using -j $JOBS)"
echo "   load avg(1m): $LOAD1 (nproc/2 = $HALF_NPROC)"
if [[ "$CONTENDED" == "1" ]]; then
    echo "   NOTE: box is under heavy contention (load > nproc/2)."
    echo "         A timeout below is more likely to mean \"box was busy\""
    echo "         than \"the gate found nothing\" -- see scripts/README.md."
fi
echo "   per-step timeout: ${TIMEOUT_SECS}s (CI_GATE_TIMEOUT_SECS to change)"
echo

# The gate's own stdout, kept so run_locked's notes are not captured by a
# step's redirect (clippy sends stdout+stderr to its JSON file).
exec {GATE_OUT_FD}>&1

FAILED=0
STEP_TIMED_OUT=0          # (b) a step got the lock, then ran past TIMEOUT_SECS
STEP_LOCK_WAIT_EXPIRED=0  # (a) a step never got the lock; it did NOT run
STEP_CHECK_FAILED=0       # (c) a step ran and failed (test, clippy, doc, ...)

# ---- stale sccache lock holder ----------------------------------------
# Logic lives in scripts/cargo-lock-lib.sh so ad-hoc scripts (scripts/queue/*)
# get the same protection -- the trap was hit repeatedly by scripts calling
# `flock` directly while only this gate carried the fix. See that file for the
# discriminator and why parentage is NOT it.
# shellcheck source=scripts/cargo-lock-lib.sh
source "$REPO_ROOT/scripts/cargo-lock-lib.sh"

ferric_ensure_cargo_shim "$REPO_ROOT"
ferric_clear_stale_sccache_lock "$LOCK_FILE"

# Clear again before EVERY lock acquisition, not just once at startup.
# Backstop since #591 (flock -o stops the inheritance). Before it, a gate's
# several cargo stages each respawned sccache, and the daemon from stage N squatted on the lock that stage N+1 then waits 4h for.
# The startup-only call cannot see that -- it ran before the daemon existed.
# MEASURED 2026-09-21: `cargo doc` sat on a lock whose only holders were a
# squatting sccache and this gate's own queued flock.
# Run "$*" under the cargo lock. The timeout wraps the COMMAND only, inside the
# lock: it bounds the build, and LOCK_WAIT_SECS bounds the queue. The old form
# (`timeout ... flock -w ...`) started the 1800 s clock while still queued, so
# with several gates waiting a step could be killed before it ever ran and be
# reported as "TIMEOUT under heavy load" (2026-10-28: five queued gates).
#
# WHO HOLDS THE LOCK. A subshell opens the lock file and takes the lock on that
# fd, so the lock lives exactly as long as the subshell. The command gets the
# fd closed ({lock_fd}>&-, which is what -o does in the wrapper form), so
# sccache cannot inherit and squat it. The flock keeps -o too (#591's rule:
# every acquisition carries it); with a numeric fd it has no command to act on.
# The command also gets GATE_OUT_FD closed: a daemon it spawns (sccache) would
# otherwise keep the gate's stdout open, and whatever reads the gate through a
# pipe (`| tee`, a tool wrapping `git push`) would never see EOF.
#
# The holder writes "PID step=NAME since=EPOCH" to $LOCK_FILE.holder while it
# holds the lock (see lock_holder for why /proc/locks cannot name it).
#
# SIGNALS. `timeout` moves itself and the command into a NEW process group, so
# a Ctrl-C / SIGHUP / SIGTERM aimed at the gate's group does not reach the
# build. The subshell does get it. It must not just die: with the lock gone,
# the next queued gate would build alongside the orphaned one (review of #593,
# reproduced). It traps INT/TERM/HUP and forwards TERM to `timeout`, which
# signals its whole group (cargo, rustc, test binaries) and sends KILL 30 s
# later. Expiry works the same way: timeout TERMs, then KILLs, its group. After
# either, the subshell waits until that group is EMPTY (KILLing it after 30 s),
# and only then exits and releases the lock. It then re-raises the signal, so
# the gate stops instead of moving on to the next step. SIGKILL cannot be
# trapped; a SIGKILL to the gate's group still orphans the build.
#
# Returns the command's status, 124/137 for a timeout, or LOCK_WAIT_EXPIRED_RC
# when the wait expired and the command never started.
#
# WAS IT A TIMEOUT? The status alone cannot say. A command can exit 124 itself,
# and 137 is any SIGKILL -- including ferric-limited's cgroup OOM kill
# (MemoryMax, no swap), which used to be reported as a TIMEOUT (review of
# #593). So run_locked sets RUN_LOCKED_TIMED_OUT=1 only when `timeout`'s status
# says expiry (124, or 137 from its --kill-after) AND the command really ran
# for TIMEOUT_SECS, timed in microseconds from just before `timeout` started
# (whole-second SECONDS could round a quick exit up to a 1 s timeout). The
# subshell reports it through a per-gate marker file; report_step reads the
# variable, not the code.
RUN_LOCKED_TIMED_OUT=0
run_locked() {
    local mark="$LOCK_FILE.timed-out.$$" status=0
    rm -f "$mark"
    ferric_clear_stale_sccache_lock "$LOCK_FILE" >&"$GATE_OUT_FD"
    (
        sig="" pid="" forwarded=0
        # Record the signal; once the build is running, forward it at once.
        # The loop below forwards too, for a signal that arrived before `pid`
        # was set. Between them no window is left in which a signal waits out
        # the whole build.
        # shellcheck disable=SC2329  # invoked by the traps below
        on_signal() {
            sig=$1
            if [[ -n $pid && $forwarded -eq 0 ]]; then
                kill -TERM "$pid" 2>/dev/null
                forwarded=1
            fi
        }
        trap 'on_signal INT' INT
        trap 'on_signal TERM' TERM
        trap 'on_signal HUP' HUP
        holder_file="$LOCK_FILE.holder"
        exec {lock_fd}>>"$LOCK_FILE" || exit 1
        flock -o -w "$LOCK_WAIT_SECS" -E "$LOCK_WAIT_EXPIRED_RC" "$lock_fd"
        rc=$?
        held=0
        [[ $rc -eq 0 ]] && held=1
        if ((held)); then
            printf '%s step=%s since=%s\n' "$BASHPID" "${RUN_LOCKED_STEP:-unnamed}" \
                "$(date +%s)" >"$holder_file.$BASHPID" 2>/dev/null &&
                mv -f "$holder_file.$BASHPID" "$holder_file" 2>/dev/null
        fi
        if ((held)) && [[ -z $sig ]]; then
            started=${EPOCHREALTIME//[!0-9]/}
            timeout --signal=TERM --kill-after=30 "${TIMEOUT_SECS}" \
                bash -c "$*" {lock_fd}>&- {GATE_OUT_FD}>&- &
            pid=$!  # timeout's pid == its process group id (it calls setpgid)
            while :; do
                # A signal that landed after the check above but before `pid`
                # was set is forwarded here rather than ignored until the end.
                if [[ -n $sig && $forwarded -eq 0 ]]; then
                    kill -TERM "$pid" 2>/dev/null
                    forwarded=1
                fi
                wait "$pid"
                rc=$?
                kill -0 "$pid" 2>/dev/null || break  # exited (and reaped)
            done
            # timeout returns when its direct child exits; the rest of its group
            # can outlive it by a moment after a TERM. Hold the lock until the
            # group is gone.
            if [[ -n $sig || $rc -eq 124 || $rc -eq 137 ]]; then
                deadline=$((SECONDS + 30))
                while kill -0 -- "-$pid" 2>/dev/null; do
                    if ((SECONDS >= deadline)); then
                        kill -KILL -- "-$pid" 2>/dev/null
                    fi
                    sleep 0.2
                done
            fi
            if [[ -z $sig ]] && ((rc == 124 || rc == 137)) &&
                ((${EPOCHREALTIME//[!0-9]/} - started >= TIMEOUT_SECS * 1000000)); then
                : >"$mark"
            fi
        fi
        ((held)) && rm -f "$holder_file"
        if [[ -n $sig ]]; then
            trap - "$sig"
            exec {lock_fd}>&-
            kill -"$sig" "$BASHPID"
        fi
        exit "$rc"
    ) || status=$?
    RUN_LOCKED_TIMED_OUT=0
    [[ -e $mark ]] && RUN_LOCKED_TIMED_OUT=1
    rm -f "$mark"
    return "$status"
}

# Name the process(es) that HOLD the lock now. `fuser` would also list every
# queued waiter, which is the wrong answer to "who is building?". /proc/locks
# is wrong too: it keeps the pid that called flock(2), and for run_locked that
# is the flock program, which has EXITED by the time anyone asks (measured).
# The live holders come from fdinfo (ferric_cargo_lock_holders); a run_locked
# holder is labelled with the step it is running, from $LOCK_FILE.holder. The
# sidecar is only a label: it is used for a pid that fdinfo confirms holds the
# lock, so a stale one (its writer was SIGKILLed) never names anyone.
lock_holder() {
    local lock="$1" pid spid="" slabel="" out="" args
    if [[ -r "$lock.holder" ]]; then
        read -r spid slabel <"$lock.holder" 2>/dev/null || true
    fi
    for pid in $(ferric_cargo_lock_holders "$lock"); do
        args="$(ps -o args= -p "$pid" 2>/dev/null | cut -c1-120)"
        if [[ "$pid" == "$spid" ]]; then
            out+="${out:+; }pid $pid ($slabel; $args)"
        else
            out+="${out:+; }pid $pid ($args)"
        fi
    done
    printf '%s' "$out"
}

# Report a locked step's status as one of three outcomes, and record which.
# TIMEOUT comes from RUN_LOCKED_TIMED_OUT (set by the run_locked just before),
# never from the status: 124 and 137 alone are ordinary failures.
report_step() {
    local name="$1" rc="$2"
    if [[ $rc -eq 0 ]]; then
        echo "-- $name: PASS --"
        return 0
    elif [[ $rc -eq $LOCK_WAIT_EXPIRED_RC ]]; then
        local holder
        holder="$(lock_holder "$LOCK_FILE")"
        echo "-- $name: NOT RUN -- never got the cargo lock in ${LOCK_WAIT_SECS}s;"
        echo "   another build held $LOCK_FILE the whole time."
        echo "   Held now by: ${holder:-nobody (it was released just after the wait)} --"
        STEP_LOCK_WAIT_EXPIRED=1
    elif [[ $RUN_LOCKED_TIMED_OUT == 1 ]]; then
        echo "-- $name: TIMEOUT after ${TIMEOUT_SECS}s holding the lock (exit $rc) --"
        STEP_TIMED_OUT=1
    elif [[ $rc -eq 137 ]]; then
        echo "-- $name: FAIL -- killed by SIGKILL before the ${TIMEOUT_SECS}s timeout"
        echo "   (exit 137: likely the ferric-limited memory cap / OOM; see dmesg) --"
        STEP_CHECK_FAILED=1
    else
        echo "-- $name: FAIL (exit $rc) --"
        STEP_CHECK_FAILED=1
    fi
    FAILED=1
    return 1
}

run_step() {
    local name="$1" rc=0
    shift
    echo "-- $name --"
    RUN_LOCKED_STEP="$name" run_locked "$@" || rc=$?
    report_step "$name" "$rc"
}

# ---- 1. cargo test (default set, no --ignored) -------------------------
# Set TEST_MODE (packages|workspace|none), TEST_PKGS and TEST_REASON.
select_test_scope() {
    TEST_MODE=workspace TEST_PKGS="" TEST_REASON=""
    if [[ "${CI_GATE_TIER:-}" == "full" ]]; then
        TEST_REASON="CI_GATE_TIER=full"
        return 0
    fi
    if [[ "${CI_GATE_TESTS_WORKSPACE:-0}" == "1" ]]; then
        TEST_REASON="CI_GATE_TESTS_WORKSPACE=1"
        return 0
    fi
    {
        IFS=' ' read -r TEST_MODE TEST_PKGS
        IFS= read -r TEST_REASON
    } < <(python3 "$REPO_ROOT/scripts/ci_test_scope.py" --gate </dev/null 2>/dev/null)
    if [[ -n "$TEST_REASON" ]]; then
        case "$TEST_MODE" in
            packages) [[ -n "$TEST_PKGS" ]] && return 0 ;;
            workspace | none) return 0 ;;
        esac
    fi
    TEST_MODE=workspace TEST_PKGS="" TEST_REASON="scope selector failed"
}

# Tests that scan the Rust files of EVERY crate, so a change anywhere can break
# them: run on their own when their crate is not in the scope.
SOURCE_GUARDS=(
    "ferric-core --test units_literal_guard"
    "ferric-cli --test ci_validation_tier_guard --test proof_links_are_live"
)

# The cargo commands for the scope. In the fast tier a crate that owns a
# deferred binary is tested by explicit target instead (see below).
build_test_cmd() {
    local c cmds=() plain=() by_target=() slow=" "
    if [[ "$CI_GATE_FAST" == "1" ]]; then
        slow=" $(ci_gate_fast_crates | tr '\n' ' ') "
    fi
    if [[ "$TEST_MODE" == "workspace" ]]; then
        plain=(--workspace)
        for c in $slow; do
            plain+=(--exclude "$c")
            by_target+=("$c")
        done
    else
        for c in $TEST_PKGS; do
            if [[ "$slow" == *" $c "* ]]; then by_target+=("$c"); else plain+=(-p "$c"); fi
        done
    fi
    (( ${#plain[@]} )) && cmds+=("cargo test ${plain[*]} -j $JOBS")
    for c in "${by_target[@]}"; do
        cmds+=("cargo test -j $JOBS $(ci_gate_fast_targets "$c")")
    done
    if [[ "$TEST_MODE" == "packages" ]]; then
        for c in "${SOURCE_GUARDS[@]}"; do
            [[ " $TEST_PKGS " == *" ${c%% *} "* ]] || cmds+=("cargo test -j $JOBS -p $c")
        done
    fi
    TEST_CMD="${cmds[0]}"
    for c in "${cmds[@]:1}"; do TEST_CMD="$TEST_CMD && $c"; done
}

TEST_SCOPE_SUMMARY="skipped (CI_GATE_SKIP_TESTS=1)"
if [[ "${CI_GATE_SKIP_TESTS:-0}" != "1" ]]; then
    select_test_scope
    TEST_SCOPE_SUMMARY="$TEST_MODE${TEST_PKGS:+: $TEST_PKGS} ($TEST_REASON)"
fi
if [[ "${CI_GATE_SKIP_TESTS:-0}" == "1" ]]; then
    echo "-- cargo test: SKIPPED (CI_GATE_SKIP_TESTS=1) --"
elif [[ "$TEST_MODE" == "none" ]]; then
    echo "-- cargo test: nothing to run ($TEST_REASON) --"
else
    # Hard cgroup ceiling (MemoryMax=8G, MemorySwapMax=0). `cargo test`
    # fans out across rayon workers, each holding its own tensors, and the
    # [memory] budget_gb knob bounds 3-index blocking only -- NOT total RSS.
    # On 2026-08-21 the att_vv10 test binary hit 3.4GB anon-rss and tripped a
    # global (CONSTRAINT_NONE) OOM: the kernel killed the test, then systemd
    # tore down the whole enclosing tmux scope (14.5G peak), taking the
    # session and this gate's own logs with it. Capping here turns that into
    # a clean single-step failure instead of a box-wide event.
    TEST_LABEL="cargo test"
    echo "   scope: $TEST_SCOPE_SUMMARY"
    if [[ "$CI_GATE_FAST" == "1" ]]; then
        # NOTE: `--skip` filters TEST FUNCTION names, not binary names, so it
        # does NOT work for deferring a whole integration binary (verified:
        # `--skip lmp2_amplitude` left all 14 of its tests running). Deferring
        # a binary means NOT BUILDING it as a target, which is what the
        # explicit-target form in build_test_cmd does.
        TEST_LABEL="cargo test (fast tier)"
        echo "   FAST TIER: deferring ${#CI_GATE_SLOW_TESTS[@]} slow integration binaries:"
        printf '     - %s\n' "${CI_GATE_SLOW_TESTS[@]}"
        echo "   These are REAL correctness tests, not probes. Run them with:"
        echo "     CI_GATE_TIER=full scripts/ci-gate.sh"
    fi
    build_test_cmd
    run_step "$TEST_LABEL" \
        "OPENBLAS_NUM_THREADS=1 $REPO_ROOT/scripts/ferric-limited --max=8G --high=7G -- bash -c '$TEST_CMD'"
fi
echo

# ---- 1b. cargo fmt --all --check (every tier) ---------------------------
# CI's fmt job runs the same check. rustfmt compiles nothing, so the step runs
# outside run_locked (the cargo shim exempts `fmt` from the compile lease too).
if [[ "${CI_GATE_SKIP_FMT:-0}" != "1" ]]; then
    echo "-- cargo fmt --all --check --"
    FMT_OUT="$(cargo fmt --all --check 2>&1)"
    FMT_RC=$?
    if [[ $FMT_RC -eq 0 ]]; then
        echo "-- cargo fmt: PASS --"
    else
        echo "$FMT_OUT" | head -60
        echo "-- cargo fmt: FAIL (exit $FMT_RC); run \`cargo fmt --all\` --"
        FAILED=1
        STEP_CHECK_FAILED=1
    fi
else
    echo "-- cargo fmt: SKIPPED (CI_GATE_SKIP_FMT=1) --"
fi
echo

# ---- 2. cargo clippy --all-targets (changed crates), allow-list checked -
# The allow-list lives in root Cargo.toml's [workspace.lints] block (each
# member crate opts in via `[lints] workspace = true`), so a plain
# `cargo clippy --all-targets` already will not emit these lints.
# This step re-runs clippy and greps its own JSON output for any
# `clippy::`-coded warning/error as a redundant, explicit check -- if the
# lints table and this list ever drift (e.g. someone edits Cargo.toml without
# reading this file), THIS is what catches it.
ALLOWED_LINTS=(
    "clippy::excessive_precision"
    "clippy::neg_multiply"
    "clippy::needless_range_loop"
    "clippy::doc_lazy_continuation"
    "clippy::derivable_impls"
    "clippy::field_reassign_with_default"
    "clippy::redundant_pattern_matching"
    "clippy::unnecessary_map_or"
    "clippy::unnecessary_min_or_max"
    "clippy::type_complexity"
    "clippy::needless_borrows_for_generic_args"
    "clippy::if_same_then_else"
    "clippy::collapsible_if"
    "clippy::neg_cmp_op_on_partial_ord"
    "unused_parens"
)

# Set CLIPPY_MODE (crates|workspace|none), CLIPPY_CRATES, CLIPPY_REASON and
# CLIPPY_MANIFESTS. A selector that crashes or prints something unexpected, or
# leaves out a line its mode needs, selects the workspace.
select_clippy_scope() {
    CLIPPY_MODE="" CLIPPY_CRATES="" CLIPPY_REASON="" CLIPPY_MANIFESTS=""
    if [[ "${CI_GATE_TIER:-}" == "full" ]]; then
        CLIPPY_MODE=workspace CLIPPY_REASON="CI_GATE_TIER=full"
        return 0
    fi
    if [[ "${CI_GATE_CLIPPY_WORKSPACE:-0}" == "1" ]]; then
        CLIPPY_MODE=workspace CLIPPY_REASON="CI_GATE_CLIPPY_WORKSPACE=1"
        return 0
    fi
    {
        IFS= read -r CLIPPY_MODE
        IFS= read -r CLIPPY_CRATES
        IFS= read -r CLIPPY_REASON
        IFS= read -r CLIPPY_MANIFESTS
    } < <(python3 "$REPO_ROOT/scripts/ci_gate_clippy_scope.py" </dev/null 2>/dev/null)
    case "$CLIPPY_MODE" in
        none) [[ -n "$CLIPPY_REASON" ]] && return 0 ;;
        crates) [[ -n "$CLIPPY_CRATES" && -n "$CLIPPY_MANIFESTS" ]] && return 0 ;;
        workspace) [[ -n "$CLIPPY_REASON" ]] && return 0 ;;
    esac
    CLIPPY_MODE=workspace CLIPPY_CRATES="" CLIPPY_REASON="scope selector failed"
    CLIPPY_MANIFESTS=""
}

# Keep stdin's compiler messages that belong to a selected crate. A message with
# no manifest_path is kept, so a change in cargo's JSON cannot hide a warning.
clippy_messages_in_scope() {
    local msgs m
    msgs="$(cat)"
    if [[ "$CLIPPY_MODE" != "crates" ]]; then
        printf '%s\n' "$msgs"
        return 0
    fi
    for m in $CLIPPY_MANIFESTS; do
        grep -F "/$m\"" <<<"$msgs"
    done
    grep -v '"manifest_path":' <<<"$msgs"
    return 0
}

CLIPPY_SCOPE_SUMMARY="skipped (CI_GATE_SKIP_CLIPPY=1)"
CLIPPY_SUMMARY_LINE=""
CLIPPY_RUN=0
if [[ "${CI_GATE_SKIP_CLIPPY:-0}" != "1" ]]; then
    select_clippy_scope
    case "$CLIPPY_MODE" in
        crates)
            CLIPPY_SCOPE_SUMMARY="crates: $CLIPPY_CRATES"
            CLIPPY_ARGS=""
            for c in $CLIPPY_CRATES; do
                CLIPPY_ARGS="$CLIPPY_ARGS -p $c"
            done
            CLIPPY_ARGS="${CLIPPY_ARGS# }"
            CLIPPY_RUN=1
            ;;
        workspace)
            CLIPPY_SCOPE_SUMMARY="workspace ($CLIPPY_REASON)"
            CLIPPY_ARGS="--workspace"
            CLIPPY_RUN=1
            ;;
        none)
            CLIPPY_SCOPE_SUMMARY="none ($CLIPPY_REASON)"
            ;;
    esac
fi

if [[ "$CLIPPY_RUN" == "1" ]]; then
    echo "-- cargo clippy $CLIPPY_ARGS --all-targets --"
    echo "   scope: $CLIPPY_SCOPE_SUMMARY"
    CLIPPY_JSON="$(mktemp /tmp/ferric-ci-gate-clippy.XXXXXX.json)"
    CLIPPY_RC=0
    RUN_LOCKED_STEP="cargo clippy" run_locked \
        "OPENBLAS_NUM_THREADS=1 cargo clippy $CLIPPY_ARGS --all-targets -j $JOBS --message-format=json" \
        > "$CLIPPY_JSON" 2>&1 || CLIPPY_RC=$?

    # "linted" is a claim about a finished run. Report anything else as what it is.
    CLIPPY_PLANNED="$CLIPPY_SCOPE_SUMMARY"
    CLIPPY_SCOPE_SUMMARY=""
    if [[ $CLIPPY_RC -eq $LOCK_WAIT_EXPIRED_RC ]]; then
        CLIPPY_SCOPE_SUMMARY="never ran, no cargo lock in ${LOCK_WAIT_SECS}s"
    elif [[ $RUN_LOCKED_TIMED_OUT == 1 ]]; then
        CLIPPY_SCOPE_SUMMARY="timed out after ${TIMEOUT_SECS}s"
    elif [[ $CLIPPY_RC -eq 137 ]]; then
        CLIPPY_SCOPE_SUMMARY="killed by SIGKILL"
    elif [[ $CLIPPY_RC -ne 0 ]]; then
        CLIPPY_SCOPE_SUMMARY="cargo exited $CLIPPY_RC"
    fi
    if [[ -n "$CLIPPY_SCOPE_SUMMARY" ]]; then
        CLIPPY_SUMMARY_LINE="clippy did NOT finish: $CLIPPY_SCOPE_SUMMARY (scope: $CLIPPY_PLANNED)"
    else
        CLIPPY_SUMMARY_LINE="clippy linted: $CLIPPY_PLANNED"
    fi

    if [[ $CLIPPY_RC -eq $LOCK_WAIT_EXPIRED_RC || $RUN_LOCKED_TIMED_OUT == 1 ||
          $CLIPPY_RC -eq 137 ]]; then
        report_step "cargo clippy" "$CLIPPY_RC"
    else
        # Build a grep -F -f pattern file from the allow-list, matched against
        # each JSON line's "code":"<lint>" field.
        PATTERN_FILE="$(mktemp /tmp/ferric-ci-gate-allowlist.XXXXXX.txt)"
        for lint in "${ALLOWED_LINTS[@]}"; do
            echo "\"code\":\"${lint}\"" >> "$PATTERN_FILE"
        done

        # Any compiler-message line with level warning/error whose code is NOT
        # in the allow-list is a gate failure. rustc/clippy JSON puts the code
        # at top level of the "message" object as {"code":{"code":"..."}}.
        ALL_VIOLATIONS="$(grep '"reason":"compiler-message"' "$CLIPPY_JSON" \
            | grep -E '"level":"(warning|error)"' \
            | grep -vF -f "$PATTERN_FILE" \
            | grep -E '"code":\{"code":"[a-zA-Z_:]+"' \
            || true)"
        VIOLATIONS="$(clippy_messages_in_scope <<<"$ALL_VIOLATIONS" | sed '/^$/d')"
        ALL_COUNT="$(sed '/^$/d' <<<"$ALL_VIOLATIONS" | wc -l)"
        SCOPED_COUNT="$(sed '/^$/d' <<<"$VIOLATIONS" | wc -l)"
        if (( ALL_COUNT > SCOPED_COUNT )); then
            echo "   ignored $(( ALL_COUNT - SCOPED_COUNT )) warning(s) in dependencies outside the scope"
        fi

        if [[ -n "$VIOLATIONS" ]]; then
            echo "-- cargo clippy: FAIL -- non-allow-listed warnings found --"
            echo "$VIOLATIONS" | python3 -c "
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    msg = obj.get('message', {})
    code = (msg.get('code') or {}).get('code', '(unknown)')
    spans = msg.get('spans', [])
    loc = ''
    for s in spans:
        if s.get('is_primary'):
            loc = f\"{s.get('file_name')}:{s.get('line_start')}\"
            break
    print(f'  {code} @ {loc}: {msg.get(\"message\", \"\")}')
" 2>/dev/null || echo "$VIOLATIONS"
            echo
            echo "   Not on the allow-list in scripts/ci-gate.sh / root Cargo.toml"
            echo "   [workspace.lints]. Either fix the code, or -- if this is a"
            echo "   numerical/formatting idiom this repo already tolerates"
            echo "   elsewhere -- add it to BOTH the allow-list here and the"
            echo "   [workspace.lints] block, with a one-line rationale."
            FAILED=1
            STEP_CHECK_FAILED=1
        elif [[ $CLIPPY_RC -ne 0 ]]; then
            echo "-- cargo clippy: FAIL (exit $CLIPPY_RC, no parseable violations -- check raw output) --"
            tail -40 "$CLIPPY_JSON"
            FAILED=1
            STEP_CHECK_FAILED=1
        else
            echo "-- cargo clippy: PASS (no warnings outside the allow-list) --"
        fi
        rm -f "$PATTERN_FILE"
    fi
    rm -f "$CLIPPY_JSON"
else
    echo "-- cargo clippy: NOT RUN -- $CLIPPY_SCOPE_SUMMARY --"
fi
echo

# ---- 2b. optional: clippy with the gpu feature (CI_GATE_GPU=1) ----------
if [[ "${CI_GATE_GPU:-0}" == "1" ]]; then
    echo "-- cargo clippy --features gpu --"
    OPENBLAS_NUM_THREADS=1 cargo clippy --workspace --all-targets --locked -j "$JOBS" \
        --features ferric-core/gpu,ferric-tensors/gpu,ferric-cli/gpu,ferric-python/gpu,ferric-benchmarks/gpu,ferric-mp2/gpu,ferric-core/test-seams,ferric-scf/test-seams,ferric-dft/test-seams,ferric-mp2/test-seams -- -D warnings \
        || { echo "RESULT: FAIL (gpu clippy)"; exit 1; }
    echo "-- cargo test ferric-cli gpu_section (gpu feature) --"
    OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cli --features gpu --locked --test gpu_section \
        || { echo "RESULT: FAIL (gpu_section)"; exit 1; }
fi

# ---- 2c. optional: cuest feature (CI_GATE_CUEST=1, needs cuEST install) ---
# Builds the ABI check against the installed cuest.h and runs the tests; the
# GPU tests SKIP on an unsupported device (see crates/ferric-cuest/README.md).
if [[ "${CI_GATE_CUEST:-0}" == "1" ]]; then
    CUEST_ROOT="${CUEST_ROOT:-$HOME/.local/cuest-0.3.0}"
    if [[ -f "$CUEST_ROOT/include/cuest.h" && -e "$CUEST_ROOT/lib/libcuest.so" ]]; then
        echo "-- cargo test ferric-cuest (cuest feature, CUEST_ROOT=$CUEST_ROOT) --"
        CUEST_ROOT="$CUEST_ROOT" OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cuest --features cuest --locked \
            || { echo "RESULT: FAIL (cuest tests)"; exit 1; }
    else
        echo "-- cuest: SKIPPED (no cuEST at $CUEST_ROOT) --"
    fi
fi

# ---- 3. complexity regression (CC/MI/cognitive vs. baselines) ----------
# Soft-skip (does not set FAILED) if the tool isn't installed -- this is a
# machine-local dev tool (`cargo install rust-code-analysis-cli`), not a
# workspace dependency every contributor is required to have. A missing
# baseline file also soft-skips (first run before anyone has generated one).
if [[ "${CI_GATE_SKIP_COMPLEXITY:-0}" != "1" ]]; then
    echo "-- complexity regression (scripts/complexity_gate.py) --"
    if command -v rust-code-analysis-cli >/dev/null 2>&1; then
        if python3 "$REPO_ROOT/scripts/complexity_gate.py"; then
            echo "-- complexity regression: PASS --"
        else
            RC=$?
            if [[ $RC -eq 2 ]]; then
                echo "-- complexity regression: SKIPPED (see message above) --"
            else
                echo "-- complexity regression: FAIL --"
                FAILED=1
                STEP_CHECK_FAILED=1
            fi
        fi
    else
        echo "-- complexity regression: SKIPPED (rust-code-analysis-cli not installed;"
        echo "   cargo install rust-code-analysis-cli to enable this check locally) --"
    fi
else
    echo "-- complexity regression: SKIPPED (CI_GATE_SKIP_COMPLEXITY=1) --"
fi
echo

# ---- 3a. ratchets (too_many_arguments, thread count), testkit dev-only --
# Three separate checks, all plain python3 with no other tool. They soft-skip
# (with a message, like the complexity step) only when python3 itself is
# missing. See scripts/too_many_arguments_ratchet.py: the number of item-level
# `#[allow(clippy::too_many_arguments)]` per crate may only go down; here it
# runs --strict, so a lowered count must also be recorded in the baseline.
# scripts/thread_count_ratchet.py does the same for reads of the thread count
# and of free memory, and for unordered parallel reductions, listed in
# thread_count_allowlist.json.
# Skip all three with CI_GATE_SKIP_RATCHET=1.
if [[ "${CI_GATE_SKIP_RATCHET:-0}" != "1" ]]; then
    if command -v python3 >/dev/null 2>&1; then
        echo "-- too_many_arguments ratchet (scripts/too_many_arguments_ratchet.py --strict) --"
        if python3 "$REPO_ROOT/scripts/too_many_arguments_ratchet.py" --strict; then
            echo "-- too_many_arguments ratchet: PASS --"
        else
            echo "-- too_many_arguments ratchet: FAIL --"
            FAILED=1
            STEP_CHECK_FAILED=1
        fi
        echo "-- thread-count ratchet (scripts/thread_count_ratchet.py --strict) --"
        if python3 "$REPO_ROOT/scripts/thread_count_ratchet.py" --strict; then
            echo "-- thread-count ratchet: PASS --"
        else
            echo "-- thread-count ratchet: FAIL --"
            FAILED=1
            STEP_CHECK_FAILED=1
        fi
        echo "-- ferric-testkit dev-only (scripts/check_testkit_dev_only.py) --"
        if python3 "$REPO_ROOT/scripts/check_testkit_dev_only.py"; then
            echo "-- ferric-testkit dev-only: PASS --"
        else
            echo "-- ferric-testkit dev-only: FAIL --"
            FAILED=1
            STEP_CHECK_FAILED=1
        fi
        echo "-- stored energies fit their molecules (scripts/check_reference_energies.py) --"
        if python3 "$REPO_ROOT/scripts/check_reference_energies.py"; then
            echo "-- reference energies: PASS --"
        else
            echo "-- reference energies: FAIL --"
            FAILED=1
            STEP_CHECK_FAILED=1
        fi
    else
        echo "-- too_many_arguments and thread-count ratchets, testkit dev-only, reference energies: SKIPPED (python3 not installed) --"
    fi
else
    echo "-- too_many_arguments and thread-count ratchets, testkit dev-only: SKIPPED (CI_GATE_SKIP_RATCHET=1) --"
fi
echo

# ---- 3b. rustdoc (was a CI-ONLY gate until 2026-09-07) -------------------
# CI runs `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
# --exclude ferric-python` and this gate did NOT, so doc-link breakage was
# invisible locally and only surfaced after a push. That cost two red-main
# incidents in one day: PR #30 (three unresolved module-doc links plus a
# public->private link in drpa_amplitude.rs) and PR #36 (a public doc
# linking the private quartet_scatter::build_d_max_shell_spin_sum). Both
# were one-line fixes a local run would have caught before the push.
#
# --exclude ferric-python is REQUIRED, not cosmetic: that crate's lib target
# is ALSO named `ferric`, so documenting it alongside crates/ferric collides
# on target/doc/ferric/index.html and hard-errors ("output filename
# collision"). CI excludes it for the same reason -- keep the two commands
# identical or this step stops predicting CI.
if [[ "${CI_GATE_SKIP_DOCS:-0}" != "1" ]]; then
    if ! run_step "rustdoc" \
        "RUSTDOCFLAGS='-D warnings' OPENBLAS_NUM_THREADS=1 cargo doc --workspace --no-deps --exclude ferric-python -j $JOBS"; then
        FAILED=1
    fi
else
    echo "-- rustdoc: SKIPPED (CI_GATE_SKIP_DOCS=1) --"
fi
echo

# ---- 4. Python tests (soft gate) -----------------------------------------
# The ferric-python crate is a cdylib -- cargo test cannot exercise it, so
# Python-side regressions slip through steps 1-3. This step runs pytest if the
# compiled extension is available; if not, it prints a note and moves on
# without setting FAILED (soft gate -- does not block the push).
#
# SCOPE: crates/ferric-python/tests/ (the binding suite). The Python `tools/` libraries and
# `experiments/` live in the smeltery repository now (mgoldey/smeltery); this repo no longer has them.
if [[ "${CI_GATE_SKIP_PYTEST:-0}" == "1" ]]; then
    echo "-- pytest: SKIPPED (CI_GATE_SKIP_PYTEST=1) --"
else
echo "-- pytest (Python bindings, soft gate) --"
SO_PATH="$(find .venv -name '*.so' -path '*/ferric/*' 2>/dev/null | head -1)"
if [[ -z "$SO_PATH" ]]; then
    SO_PATH="target/release/libferric.so"
fi
PYTEST_PATHS=(crates/ferric-python/tests/)
if [[ -f "$SO_PATH" ]]; then
    # Report what the extension RESOLVES to, not the symlink. In a git
    # worktree the .venv entry is a symlink into the MAIN checkout's
    # target/release, so pytest can load a build of a DIFFERENT branch while
    # this line claims the local one was tested. That produced a confident
    # wrong diagnosis once already: "module 'ferric' has no attribute
    # 'd3bj_energy'" and "run_dft() got an unexpected keyword argument
    # 'dispersion'" were a stale .so, not code defects.
    SO_REAL="$(readlink -f "$SO_PATH" 2>/dev/null || echo "$SO_PATH")"
    echo "   extension: $SO_PATH"
    if [[ "$SO_REAL" != "$SO_PATH" ]]; then
        echo "     -> $SO_REAL"
        if [[ "$SO_REAL" != "$PWD"/* ]]; then
            echo "   WARNING: that extension is OUTSIDE this checkout ($PWD)."
            echo "            pytest is testing a build of some other branch."
            echo "            Rebuild here and repoint the symlink:"
            echo "              cargo build --release -p ferric-python"
            echo "              ln -sf \$PWD/target/release/libferric.so $SO_PATH"
        fi
    fi
    echo "   paths:     ${PYTEST_PATHS[*]}"
    # Make the extension we just VALIDATED the one pytest actually imports.
    #
    # Finding a .so on disk does not put it on sys.path. `uv run --no-sync`
    # uses the project venv, and in a linked worktree that venv usually has
    # no ferric installed at all -- so pytest would import whatever ferric
    # the interpreter happened to resolve (e.g. a months-old pyenv
    # site-packages copy) or nothing. Either way the "extension: <path>"
    # line above was a promise the run did not keep: 180 tests failed in a
    # worktree with `run_dft() got an unexpected keyword argument
    # 'dispersion'` -- a kwarg this very tree defines -- which reads as a
    # code regression and is really a stale import.
    #
    # `ferric` is a PACKAGE, so a directory holding the bare .so does not
    # shadow it; Python needs a `ferric/` dir with an __init__.py beside a
    # correctly-named extension. Build that in a temp dir and prepend it.
    GATE_PYSHIM="$(mktemp -d)"
    mkdir -p "$GATE_PYSHIM/ferric"
    _gate_init="$(find . -path '*/ferric/__init__.py' -not -path './target/*' 2>/dev/null | head -1)"
    if [[ -n "$_gate_init" ]]; then
        # The whole pure-Python package, not just __init__.py: submodules
        # such as ferric.fcidump / ferric.molden live beside it. The
        # correctly-named extension symlink below wins over any copied .so
        # (Python tries EXT_SUFFIX first).
        cp -R "$(dirname "$_gate_init")/." "$GATE_PYSHIM/ferric/"
    else
        # Minimal re-export: mirrors the wheel's __init__.py.
        printf 'from .ferric import *  # noqa: F401,F403\n' > "$GATE_PYSHIM/ferric/__init__.py"
    fi
    _gate_abi="$(uv run --no-sync python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))' 2>/dev/null)"
    [[ -z "$_gate_abi" ]] && _gate_abi=".cpython-311-x86_64-linux-gnu.so"
    ln -sf "$(cd "$(dirname "$SO_PATH")" && pwd)/$(basename "$SO_PATH")" \
           "$GATE_PYSHIM/ferric/ferric${_gate_abi}"
    trap 'rm -rf "$GATE_PYSHIM"' EXIT
    if ! PYTHONPATH="$GATE_PYSHIM${PYTHONPATH:+:$PYTHONPATH}" \
         uv run --no-sync python -c 'import ferric' 2>/dev/null; then
        echo "   WARNING: the validated extension is NOT importable; pytest"
        echo "            results below say nothing about this tree's code."
    fi
    # libxtb resolves from the multiarch subdir; harmless when xtb is absent
    # (those suites skip themselves).
    if PYTHONPATH="$GATE_PYSHIM${PYTHONPATH:+:$PYTHONPATH}" \
       LD_LIBRARY_PATH="$HOME/.local/lib/x86_64-linux-gnu:$HOME/.local/lib:${LD_LIBRARY_PATH:-}" \
       OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest "${PYTEST_PATHS[@]}" --ignore=crates/ferric-python/tests/test_derivation_scripts.py -q 2>&1; then
        echo "-- pytest: PASS --"
    else
        echo "-- pytest: FAIL (soft gate -- not blocking push) --"
    fi
else
    echo "-- pytest: SKIPPED (extension not built;"
    echo "   cargo build --release -p ferric-python to enable) --"
fi
fi
echo

# ---- summary ------------------------------------------------------------
echo "== gate summary =="
echo "   ${CLIPPY_SUMMARY_LINE:-clippy linted: $CLIPPY_SCOPE_SUMMARY}"
echo "   tests scope: $TEST_SCOPE_SUMMARY"
echo "   load avg(1m) at start: $LOAD1 (nproc/2 = $HALF_NPROC, contended=$CONTENDED)"
if [[ "$FAILED" == "1" ]]; then
    # One line per outcome that occurred: a gate can hit more than one.
    if [[ "$STEP_LOCK_WAIT_EXPIRED" == "1" ]]; then
        echo "   RESULT: NOT RUN -- a step never got the cargo lock in ${LOCK_WAIT_SECS}s;"
        echo "           another build held $LOCK_FILE the whole time. Nothing was"
        echo "           tested by that step, so this says nothing about correctness."
        echo "           Check who holds it (lslocks | grep ferric-cargo) and retry; raise"
        echo "           CI_GATE_LOCK_WAIT_SECS to queue longer."
    fi
    if [[ "$STEP_TIMED_OUT" == "1" && "$CONTENDED" == "1" ]]; then
        echo "   RESULT: TIMEOUT under heavy load -- box was busy (load $LOAD1 > nproc/2"
        echo "           = $HALF_NPROC). A step held the cargo lock for ${TIMEOUT_SECS}s"
        echo "           and did not finish. This is NOT necessarily a correctness problem."
        echo "           Retry when the box is quieter, or raise CI_GATE_TIMEOUT_SECS."
        echo "           If you must push now: git push --no-verify (this SKIPS the"
        echo "           gate entirely -- only do this with an explicit note in your"
        echo "           push/PR that the gate was bypassed, not silently passed)."
    elif [[ "$STEP_TIMED_OUT" == "1" ]]; then
        echo "   RESULT: TIMEOUT (load looked normal -- investigate: hung test? deadlock?)."
    fi
    if [[ "$STEP_CHECK_FAILED" == "1" ||
          ( "$STEP_LOCK_WAIT_EXPIRED" == "0" && "$STEP_TIMED_OUT" == "0" ) ]]; then
        echo "   RESULT: FAIL -- see above for the failing test(s) or clippy violation(s)."
    fi
    exit 1
else
    if [[ "$CI_GATE_FAST" == "1" && "${CI_GATE_SKIP_TESTS:-0}" != "1" ]]; then
        echo "   RESULT: PASS (FAST TIER -- ${#CI_GATE_SLOW_TESTS[@]} slow integration"
        echo "           binaries were NOT run: ${CI_GATE_SLOW_TESTS[*]})"
        echo "           This is not full coverage. Full suite: CI_GATE_TIER=full scripts/ci-gate.sh"
    else
        echo "   RESULT: PASS"
    fi
    exit 0
fi
