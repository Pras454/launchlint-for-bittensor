# Architecture

LaunchLint for Bittensor is a static repository linter (not an
incentive simulator and not a readiness/migration scanner): a one-way
pipeline, Python standard library only,
no network calls, and no writes to the target repository:

```
target repo path
  -> scanner   walk files (skip .git/venv/node_modules, size-capped,
               symlink-safe), classify, parse Python ASTs (a syntax
               error becomes a finding, never a crash), blank
               docstrings/comments for pattern rules
  -> rules     four independent checkers (structure, security,
               incentive, config); each takes the shared ScanContext
               and returns Findings with rule_id, severity,
               file:line, message, and a one-line fix
  -> scoring   category score = 100 - severity penalties (critical
               40 / high 20 / medium 10 / low 4, repeats discounted
               after the third); total = weighted mean (security
               30%, structure 25%, incentive 25%, config 20%);
               PASS requires score >= gate AND zero criticals
  -> report    deterministic Markdown (humans/PRs) and JSON (CI),
               findings sorted severity -> file -> line -> rule_id;
               secret values are never emitted, only locations
  -> cli       argparse front end; exit 0 PASS / 1 FAIL / 2 usage
```

Design choices:

- **Rooted in template conventions, not generic lint.** Rules encode
  what the official Bittensor subnet template expects: miner and
  validator entrypoints, an explicit synapse/protocol, validators
  writing normalized weights via `set_weights`, netuid/axon port from
  config rather than literals, wallet material never in git.
- **Honest heuristics.** Incentive rules say a pattern was "not
  found" and cap severity at high; only a live run proves incentive
  behaviour, and this tool deliberately claims no chain/testnet
  integration.
- **False-positive guards.** Placeholder secrets, comments and
  docstrings, and test/fixture paths do not trigger findings; a
  docstring mentioning `set_weights` does not count as calling it.
- **CI-first.** Exit codes, `--fail-under`, `--category`, JSON schema,
  and a composite GitHub Action that posts the report to the job
  summary. Zero dependencies means clone-and-run anywhere.
