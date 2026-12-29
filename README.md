# LaunchLint for Bittensor

**Static readiness and safety checker for Bittensor subnet repositories.**
One command scores a subnet repo before testnet/mainnet launch and fails
CI when the basics are missing: no miner/validator entrypoint, no
protocol, a committed mnemonic or wallet file, a validator that never
calls `set_weights`, hardcoded netuid/port, and hundreds of other launch
blockers (272 rules in total) — each finding with `file:line`, severity,
and a concrete fix.

> Honest label: this is a **static checker with a fixture-based demo**.
> It does not connect to the Bittensor chain, testnet, or any wallet,
> and it does not claim live integration. Rules are heuristics over
> source patterns rooted in the official subnet template conventions.

## Quick start

No dependencies — Python 3.9+ standard library only. Clone and run:

```bash
git clone https://github.com/Pras454/launchlint-for-bittensor
cd launchlint-for-bittensor
python3 -m preflight check fixtures/bad-subnet --summary    # FAIL, score 22.9, exit 1
python3 -m preflight check fixtures/good-subnet --summary   # PASS, score 100, exit 0
python3 -m preflight check /path/to/your-subnet --format json --out report.json
```

`--summary` shows only the top findings per category (with a count of
the rest) for a quick read; score, verdict, and exit code are unchanged.
Demo video: [demo/launchlint-demo.mp4](demo/launchlint-demo.mp4).

Optional install for the `preflight` console command:

```bash
pip install .
preflight check /path/to/your-subnet --fail-under 70
```

Exit codes: `0` PASS, `1` FAIL (score under `--fail-under`, default 70,
or any critical finding), `2` usage error.

## What it checks (272 rules, 4 categories)

| Category | Weight | Examples |
| --- | ---: | --- |
| structure | 25% | STR001/2 miner & validator entrypoints, STR003 protocol/synapse, STR004 unparseable Python, STR005 dependency declaration, STR006 README |
| security | 30% | SEC001 mnemonic/seed/private-key literal, SEC002 committed wallet/key file, SEC003 hardcoded API key, SEC004 eval/exec/pickle, plus secret-pattern guards |
| incentive | 25% | INC001 no `set_weights`, INC002 hardcoded weights, INC003 no normalization, INC004 no query timeout, INC005 no try/except, INC012+ weight-guard and incentive-transform analysis (weights transformed separately from UIDs until they no longer reflect miner scores) |
| config | 20% | CFG001 hardcoded netuid, CFG002 hardcoded axon port, CFG003 env without example config, CFG004 committed `.env`, CFG005 unpinned deps, CFG006 magic timing, CFG007 HTTP without timeout |

Full rule-by-rule catalog: [docs/RULES.md](docs/RULES.md).

Scoring: each category starts at 100; penalties are critical −40,
high −20, medium −10, low −4 (repeated rule findings discounted after
the third). The total is the weighted mean. **Any critical finding
fails the gate regardless of score** — a committed secret cannot be
averaged away. Secret values are never copied into reports, only the
location and pattern kind, so reports are safe to post on a PR.
Placeholders, comments/docstrings, and test/fixture paths are guarded
against false positives.

Reports: Markdown for humans/PRs, stable JSON schema for CI tooling
(see `examples/`).

## GitHub Action

```yaml
- uses: Pras454/launchlint-for-bittensor@main
  with:
    path: .
    fail-under: "70"
```

The action writes the Markdown report to the job summary and fails the
job when the gate fails.

## Tests

```bash
python3 -m unittest discover -s tests   # 761 tests, stdlib only
```

Covers both fixtures end-to-end (good PASS ≥ 90, bad FAIL < 40 with the
designed rule set, fixing the bad fixture raises the score), secret
redaction, JSON schema, determinism, scoring math, CLI exit codes, and
false-positive guards.

## Architecture

`scanner` walks the repo once (ignoring `.git`, venvs, binaries;
parsing Python ASTs; blanking docstrings/comments for pattern rules) →
four rule modules return `Finding`s → `scoring` computes category and
total scores → `report` renders Markdown/JSON → `cli` maps the verdict
to an exit code. Deterministic output, no network calls, no writes to
the target repo. See `docs/architecture.md`.

## How it differs

LaunchLint is a **static linter for the repository itself** — structure,
security, incentive-code patterns, and configuration — that runs offline
in CI before a subnet ever reaches testnet. It does not simulate
miner/validator behaviour or incentive economics (the focus of
simulation-plus-CI-gate tools in this track, including the existing
project named "Subnet Preflight" by pedi.eth), and it is not a
readiness/migration scanner that assesses whether an existing subnet
repo is ready to move or upgrade (the focus of bt-ready). LaunchLint
answers one narrower question with file:line evidence: *does this repo
contain launch-blocking defects — committed secrets or wallet files,
missing entrypoints or protocol, a validator with no `set_weights`
pattern, hardcoded netuid/ports — right now?* No chain connection, no
simulation, no wallet access.

## Limitations

Heuristics can miss obfuscated secrets and can flag unusual but valid
layouts; incentive rules report that a pattern was *not found*, not
that the subnet is certainly broken. LaunchLint complements — never
replaces — running the subnet on testnet.

## Disclosure

Built for the 2026 Bittensor Global Hackathon (HackQuest, Track 2:
Tools and Infrastructure), solo. An offline security-rule spike was
explored on 18 Dec 2026; this submission codebase (CLI, scanner,
four rule categories, scoring, reports, fixtures, tests) was built
starting 21 Dec 2026 during the hackathon period. AI-assisted
development was used; all code is original to this repo. The working
title "Subnet Preflight" was changed to LaunchLint for Bittensor on
21 Dec 2026 after a gallery check found an existing, unrelated project
with that name; the rename is branding only and the tools differ in
scope (see "How it differs").

## License

MIT — see `LICENSE`.
