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
- Wallet Address: 0xC23633E60a025a4e941C20f0ec2d46eD167B9F0B
  (decided by Bagus 28 Dec 2026; prize payout address)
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
22.9/100 with 265 findings; the healthy fixture scores 100/100.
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

## Rubric mapping (Track 2)

- Practical utility and impact (25%): one command, CI gate, fixes
  included; catches launch blockers teams actually ship.
- Technical execution and reliability (25%): 269 rules, 752 tests,
  stdlib only, deterministic output, JSON + Markdown reports.
- Developer experience (15%): zero install beyond Python, summary
  mode, exit codes, GitHub Action.
- Interoperability and extensibility (15%): category filters,
  JSON reports, rule modules per category.
- Problem relevance (10%): pre-launch readiness for subnet teams.
- Originality (10%): incentive-transform analysis — detecting when
  transformed weights no longer reflect measured miner scores.

## Still needed before final submit

1. Telegram handle for the form.
1b. Re-render demo/launchlint-demo.mp4: on-screen text still shows
   262 rules / 258 findings (current: 269 rules / 265 findings);
   narration and slide text must stay fully English.
2. Final submit click on HackQuest (Start Submit) — registration
   completes through that form; there is no separate register step.
3. KYC only if winning, for USDC payout.
