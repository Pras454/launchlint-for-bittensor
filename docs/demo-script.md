# Demo video script (English, 63 seconds)

Final video: `demo/launchlint-demo.mp4` (1280×720, 63 s). All narration
and on-screen text in English. Static checker with a fixture-based demo;
no live chain or wallet is shown or claimed. Verified numbers:
272 rules, 761 tests, broken fixture score 22.9 with 268 findings
(2 critical, 7 high, 254 medium, 5 low), healthy fixture 100/100 PASS.

1. **Hook (0:00–0:08)** — "A mnemonic sits in your repo. Your subnet
   can fail before it ever reaches testnet." On screen: title,
   `272 rules · 761 tests · zero dependencies`.
2. **One command (0:08–0:16)** — "One command checks your whole repo.
   Two hundred seventy-two rules run offline. No chain, no wallet."
   On screen: `python3 -m preflight check .`, the four categories
   (security, structure, incentive, config), broken-fixture command.
3. **Broken fixture (0:16–0:24)** — "The broken fixture scores
   twenty-two point nine and fails. Two hundred sixty-eight findings."
   On screen: `fixtures/bad-subnet`, Score 22.9/100 FAIL,
   Findings: 268 (2 critical, 7 high, 254 medium, 5 low).
4. **File and line (0:24–0:32)** — "Every finding shows file and
   line, with a concrete fix. Secrets are never printed." On screen:
   SEC001 `neurons/miner.py:7`, SEC002 `wallets/hotkey`,
   INC002 `neurons/validator.py:13`.
5. **Critical gate (0:32–0:40)** — "One critical finding always fails
   the gate, no matter the average score." On screen: the critical
   findings and the gate rule.
6. **Healthy fixture (0:40–0:48)** — "Now the healthy fixture runs.
   One hundred out of one hundred. Pass." On screen:
   `fixtures/good-subnet`, Score 100/100 PASS, Findings: 0.
7. **Exit code + CI (0:48–0:55)** — "Exit code zero means go. The
   same gate runs in GitHub Actions CI." On screen: category scores
   100/100, `exit code 0 — safe to launch`.
8. **Close (0:55–1:03)** — "Seven hundred sixty-one tests guard the
   rules. LaunchLint. Check before you launch." On screen:
   `272 rules · 761 tests`, zero dependencies, offline, MIT.
