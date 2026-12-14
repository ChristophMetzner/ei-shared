# Benchmarks: how fast is neurolib on your laptop?

Every student runs the benchmark once in week 1 and submits the result by pull request. The results tell us how long simulations take on the laptops we actually use, and whether the cost estimates in the project descriptions hold. Each result is one folder: `<date>_<machine>/`.

## What it measures (about 5–15 minutes)

- **Single runs** of the Wilson–Cowan model on the 80-region connectome: 10 s and 60 s at dt = 0.1, 0.2 and 0.5 ms, and 60 s and 120 s with BOLD.
- **Parallel runs**: how much faster a batch of simulations gets when several run at once.
- **Compile time** of a fresh Python process and **peak memory** of a 60 s run.
- **Accuracy**: how much a few provisional features change at coarser dt or with 4 × 10 s instead of 60 s, compared with the spread across noise seeds.

## Before you start

- Plug in the charger and set the power mode to *best performance*.
- Close other programs (browser, video calls, cloud sync). They distort the timings.
- You need [uv](https://docs.astral.sh/uv/), git and a GitHub account. The [GitHub CLI](https://cli.github.com/) (`gh`) makes the steps below shorter.

## Run and submit

```bash
gh repo fork ChristophMetzner/ei-shared --clone
cd ei-shared
git switch -c bench/<your-github-name>
uv sync
uv run python -m ei_shared.bench
```

Check the printed summary, then:

```bash
git add benchmarks
git commit -m "Benchmark: <machine label from the folder name>"
git push -u origin HEAD
gh pr create --fill
```

Without the GitHub CLI: fork the repository on github.com, clone your fork, and open the pull request on github.com after pushing.

Short on time? `uv run python -m ei_shared.bench --quick` takes 1–5 minutes, measures timing only, and is also welcome.

## What is recorded

CPU model, number of cores, RAM, operating system and versions of Python, neurolib, numba and numpy, plus the measurements. No host name, user name or file paths. The folder name is built from the CPU model, core count and RAM.

## For the supervisor

```bash
uv run python -m ei_shared.bench --collect benchmarks
```

writes `benchmarks/overview.md` with one row per machine next to the figures from the portfolio document.
