# Writing documentation

The user guide is the mdBook under `site/src`; its table of contents is
`site/src/SUMMARY.md`. The derivations are a separate book under `book/`, with
its own [style guide](https://github.com/mgoldey/ferric/blob/main/book/STYLE.md).

## Where a piece of text belongs

| Home | Holds |
|---|---|
| Notebook (`examples/notebooks/`) | One question about a molecule, answered by running ferric, changing an input and reading a plot. An equation appears only if the next cell computes it. |
| This guide (`site/src`) | Which call to make, its options, units, limits and cost. |
| Book (`book/src`) | Why an equation is true and how the code computes it. |

A test for a notebook: delete the `run_*` calls. If the argument still stands,
it belongs in the book. A new notebook is listed in `site/src/learn.md`, the
one list of notebooks. The notebooks listed there under "How it works" are
exempt from this test, because they open up a method instead of using it.

Notebooks are committed without outputs. The nightly CI run executes them, and
the Pages workflow publishes the result under `/notebooks/`. A check that is
not part of the lesson goes in
`crates/ferric-python/tests/notebook_checks/<notebook stem>.py`, which runs in
the notebook's kernel after its last cell.

## Build and check

CI pins [mdBook 0.4.40](https://github.com/rust-lang/mdBook/releases/tag/v0.4.40).

```bash
mdbook serve site                                 # preview
mdbook build site
python3 scripts/check_doc_links.py site/book      # links and headings
uvx ruff@0.15.8 format .                          # also formats Python in Markdown
python3 scripts/check_doc_style.py                # word list, report only
```

| Check | Fails on | Runs |
|---|---|---|
| `check_doc_links.py` | a missing page or heading | every pull request that touches Markdown |
| `ferric-cli` documentation tests | an input key without a row in [the input reference](../reference/input.md), a row for a key that does not exist, or a `toml` block the CLI rejects | pull requests that touch code, and nightly |
| `check_doc_snippets.py` | a marked Python block that raises or prints something else | nightly, and in the Python tests |

A pull request that changes only Markdown does not run the second row. If you
edit an input table or a `toml` block, run it yourself:

```bash
cargo test -p ferric-cli --lib doc_tests
```

## Tested examples

| Marker, on the line above a block | Effect |
|---|---|
| `<!-- doctest -->` | runs the Python block |
| `<!-- doctest: atol=1e-6 -->` | sets the tolerance for numbers (default `1e-8`) |
| `<!-- doctest-output -->` | marks a `text` block as the expected output |
| `<!-- doctest: skip -->` | leaves out a `toml` block that is invalid on purpose |

Marked blocks on a page run in order in one interpreter, in an empty directory,
so they cannot rely on files from the repository. A `text` block directly after
a marked block is its expected output.

## Style

- Lead with what the page or section is for. Put the general case before
  special ones.
- State current facts in the present tense, and use the imperative for
  instructions. The history of a change belongs in the commit message.
- Keep sentences under about 25 words. Put parameters and limits in tables.
- Give a measured value with its unit, system, basis and reference program. If
  a number cannot be traced to a test, an example or a run, leave it out.
- State a warning once and link to it.
- When you edit a page, keep its numbers, units, limits and error conditions.

| Avoid | Example | Write |
|---|---|---|
| Intensifiers | "a genuinely missing record" | "a missing record" |
| Jargon and figures of speech | "the ascending order is load-bearing" | "the sum must run in ascending order" |
| "Not X but Y" for emphasis | "not a convergence failure but a different basin" | "each converges to its own solution" |
| Marketing words | "a high-performance engine" | "an engine", with a measured time if speed matters |
| Capitals and bold for emphasis | "the fix is NOT applied" | "the fix is not applied" |
| `--` as a dash | "Step 1b -- relax the pose" | "Step 1b: relax the pose" |

Dates on measurements stay, because they say when a number was obtained.
`check_doc_style.py` counts the listed words. Read each hit; some are correct
where they stand.
