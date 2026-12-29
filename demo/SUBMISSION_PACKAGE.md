# LaunchLint for Bittensor — HackQuest submission package

Prepared 28 Dec 2026. NOT submitted yet. Deadline: 19 Jan 2027
22:59 UTC+8 (21:59 WIB). Track 2: Developer Tools & Infrastructure.

One sentence: subnet teams run one command before launch and get a
scored readiness verdict with file:line fixes, instead of finding
hardcoded weights, committed secrets, and missing metagraph sync
after they are already live.

## Form fields (ready to fill)

- Project name: LaunchLint for Bittensor
- Track: Developer Tools & Infrastructure (Track 2)
- GitHub repo: https://github.com/Pras454/launchlint-for-bittensor
- GitHub username: Pras454
- Demo video: demo/launchlint-demo.mp4 in the repo (English narration)
- Wallet Address: (fill from Bagus's decided payout wallet at submit time — not recorded in this public file)
- Telegram: (fill from Bagus's account at submit time — not recorded here)

## Short description

LaunchLint is a static readiness and safety checker for Bittensor
subnet repositories. One command scores a subnet repo before
testnet/mainnet launch and fails CI when the basics are missing: no
miner/validator entrypoint, no protocol, a committed mnemonic or
wallet file, a validator that never calls set_weights, hardcoded
weights, no metagraph sync, and 250+ other launch blockers. Every
finding carries file, line, severity, and a concrete fix. Zero
dependencies: Python 3.9+ standard library only.

## Pitch

Subnet teams copy the template, tweak the incentive, and launch.
The failures are boring and predictable: weights hardcoded during
testing, a hotkey committed to git, a validator scoring a stale
metagraph, transforms applied to weights until they no longer
reflect miner scores. LaunchLint catches these before launch, in
CI, with a score and a gate: PASS at 70+ with no critical findings,
FAIL otherwise, exit code 1. The bundled broken fixture scores
22.9/100 with 268 findings; the healthy fixture scores 100/100.
`--summary` shows the top findings per category for a quick read;
the full report and JSON output feed dashboards and PR comments.

## Go-to-market (honest)

Free and open source. Distribution is the Bittensor developer
community itself: subnet template users, hackathon teams, and
validator operators who already run CI. The wedge is the CI gate
(GitHub Action included in the repo): once LaunchLint runs on every
pull request, it stays. No revenue claim is made; the goal is
adoption as the default pre-launch check, with paid hosted reports
only if teams ask for them. Honest limits: LaunchLint is a static
checker with fixture-based demos. It does not connect to the
Bittensor chain, testnet, or any wallet, and does not claim live
integration. Rules are heuristics over source patterns rooted in
the official subnet template conventions.

## Rubric mapping (Track 2) — evidence per demo timestamp

Demo: `demo/launchlint-demo.mp4`, 63 seconds, English narration.
Timestamps below were read from the actual video frames on
30 Dec 2026 (not the older 2-minute script in docs/demo-script.md).

| Rubric | Weight | Demo evidence | Repo evidence |
| --- | ---: | --- | --- |
| Practical utility and impact | 25% | 0:20–0:35 broken fixture FAILs 22.9/100 with SEC001 mnemonic and SEC002 wallet file at file:line; 0:35–0:45 healthy fixture PASSes 100/100, exit 0 | `fixtures/bad-subnet`, `fixtures/good-subnet`, `examples/bad-report.md` |
| Technical execution and reliability | 25% | 0:50–1:03 zero dependencies, Python 3.9+ stdlib only, offline, deterministic, MIT | 272 rules, 761 tests (`python3 -m unittest discover -s tests`), JSON + Markdown reports |
| Developer experience | 15% | 0:10–0:20 one command `python3 -m preflight check .`, four categories; 0:45–0:50 GitHub Action gate blocks the merge | `--summary` mode, exit codes 0/1/2, `action.yml` |
| Interoperability and extensibility | 15% | 0:45–0:50 report lands in the Actions job summary | category filters, stable JSON schema in `examples/`, one rule module per category in `preflight/rules/` |
| Problem relevance | 10% | 0:00–0:10 hook: a mnemonic in the repo, weights hardcoded from testing | honest label in README: static checker, no chain/wallet claim |
| Originality | 10% | 0:20–0:35 INC002 hardcoded weights flagged beside the criticals | incentive-transform analysis: weights transformed separately from UIDs until they no longer reflect measured miner scores (full catalog in `docs/RULES.md`) |

Verified 30 Dec 2026: bad fixture scores 22.9/100 FAIL with 268
findings (2 critical, 7 high, 254 medium, 5 low), exit 1; good
fixture scores 100/100 PASS, exit 0. Test suite registers 761
test cases, matching 761 anchored `def test` definitions; the
earlier 999 count came from unanchored grep matching `def test`
inside string fixtures, not real test methods. 761 is the number
to quote.

Known stale numbers in the current demo video: it says 270 rules,
755 tests, and 266 findings. Current verified numbers are 272
rules, 761 tests, 268 findings. Re-render the demo before submit
so the video matches the repo, or the mismatch will read as an
unverified claim.

## Still needed before final submit

1. Telegram handle for the form.
2. Re-render demo video with current numbers (272 rules, 761
   tests, 268 findings) — current video says 270/755/266.
3. Push README/docs updates to the public GitHub repo so judges
   see the scannable README (436 KB → 6 KB, catalog in
   docs/RULES.md).
4. Track entry ratio on HackQuest (competitors in Track 2) —
   not yet recorded; check before final submit.
5. Final submit click on HackQuest (Start Submit) — registration
   completes through that form; there is no separate register step.
6. KYC only if winning, for USDC payout.
