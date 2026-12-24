# LaunchLint for Bittensor — pitch (Track 2: Tools and Infrastructure)

## Problem

New subnet teams copy the template, wire a miner and validator, and
discover launch blockers late: a mnemonic or wallet file committed to
git, a validator that never calls `set_weights` (miners earn nothing),
hardcoded weights, a hardcoded netuid that breaks the testnet→mainnet
move, no query timeout so one slow miner stalls the loop. These are
cheap to catch statically and expensive to catch after registration.

## Product

LaunchLint for Bittensor is a static readiness and safety checker for
Bittensor subnet repositories: a zero-dependency Python CLI plus a
GitHub Action. One command scores a repo 0–100 across structure,
security, incentive, and config (178 rules), lists every finding with
`file:line`, severity, and a concrete fix, and fails CI when the score
is under the gate or any critical finding exists. Markdown reports for
PRs, stable JSON for tooling, secret values always redacted.

Honest scope: static checker, fixture-based demo. No chain, testnet,
or wallet integration is claimed.

## Differentiation

Neighbouring Track 2 tools simulate miner/validator behaviour and
incentive economics with a CI gate (e.g. the existing project named
"Subnet Preflight" by pedi.eth — the reason this project was renamed
to LaunchLint for Bittensor on 21 Dec 2026), monitor live subnet
health, analyse subnet economics, or scan an existing subnet repo for
readiness/migration issues (e.g. bt-ready). LaunchLint does none of
those: it is a static linter that checks the repository itself —
structure, security, incentive-code patterns, config — for
launch-blocking defects, in CI, on every pull request, offline, with
file:line evidence and a concrete fix per finding. It runs before
simulation or testnet, and deliberately claims no chain, wallet, or
simulation capability.

## Users and go-to-market

Primary users: first-time subnet builders and hackathon teams moving
from template to testnet. Distribution is the GitHub Action
marketplace listing plus the subnet template community: add one
workflow snippet and every PR is gated. Free and MIT-licensed to
maximise adoption; a hosted report/badge service is the natural
monetisation path once the rule pack is community-trusted.

## Roadmap

Rule packs per subnet archetype, SARIF output for GitHub code
scanning, auto-fix suggestions for config rules, and a public
readiness badge for subnet repos.
