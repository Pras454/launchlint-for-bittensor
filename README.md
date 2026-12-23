# LaunchLint for Bittensor

**Static readiness and safety checker for Bittensor subnet repositories.**
One command scores a subnet repo before testnet/mainnet launch and fails
CI when the basics are missing: no miner/validator entrypoint, no
protocol, a committed mnemonic or wallet file, a validator that never
calls `set_weights`, hardcoded netuid/port, and 113 other launch
blockers (121 rules in total) — each finding with `file:line`, severity,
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
python3 -m preflight check fixtures/bad-subnet    # FAIL, score 22.9, exit 1
python3 -m preflight check fixtures/good-subnet   # PASS, score 100, exit 0
python3 -m preflight check /path/to/your-subnet --format json --out report.json
```

Optional install for the `preflight` console command:

```bash
pip install .
preflight check /path/to/your-subnet --fail-under 70
```

Exit codes: `0` PASS, `1` FAIL (score under `--fail-under`, default 70,
or any critical finding), `2` usage error.

## What it checks (121 rules, 4 categories)

| Category | Weight | Examples |
| --- | ---: | --- |
| structure | 25% | STR001/2 miner & validator entrypoints, STR003 protocol/synapse, STR004 unparseable Python, STR005 dependency declaration, STR006 README |
| security | 30% | SEC001 mnemonic/seed/private-key literal, SEC002 committed wallet/key file, SEC003 hardcoded API key, SEC004 eval/exec/pickle, SEC005 `shell=True`, SEC006 `.gitignore` coverage, SEC007 plain `http://`, SEC008 axon served without blacklist/allowlist, SEC009 TLS verification disabled (`verify=False`), SEC010 `torch.load` without `weights_only=True` |
| incentive | 25% | INC001 no `set_weights` pattern, INC002 hardcoded weights, INC003 no normalization, INC004 no query timeout, INC005 no try/except in validator loop, INC006 no score logging, INC007 no metagraph sync/refresh, INC008 hardcoded miner UIDs in query, INC009 no response status check before scoring, INC010 no serving-axon (is_serving) filter before query, INC011 no validator-permit exclusion before query, INC012 unchecked `set_weights` result (bare call), INC013 no non-finite (NaN/inf) weight guard before `set_weights`, INC014 no non-negative (negative-score) weight guard before `set_weights`, INC015 no all-zero/zero-sum weight guard before `set_weights`, INC016 no UID/weight length-equality guard before `set_weights`, INC017 no duplicate-UID guard before `set_weights`, INC018 no UID range guard (`0 <= uid < metagraph.n`) before `set_weights`, INC019 float-risk UIDs (e.g. topk `.values.tolist()`) sent to `set_weights` with no integer conversion/type validation, INC020 `set_weights` literal `netuid` provably differs from the metagraph/config `netuid` scored in the same scope, INC021 per-UID `set_weights` inside a loop (`uids=[uid]`), INC022 weights/scores sorted separately from the UID list before `set_weights`, INC023 weights/scores shuffled or reversed separately from the UID list before `set_weights`, INC024 weights/scores sliced, padded, or deleted separately from the UID list before `set_weights`, INC025 weights/scores filtered separately from the UID list before `set_weights` (`[w for w in weights if w > 0]`, `weights[mask]`, `topk(...).values`), INC026 weights/scores deduplicated separately from the UID list before `set_weights` (`list(set(weights))`, `np.unique(scores)`, `list(dict.fromkeys(weights))`), INC027 weights/scores from two or more vectors concatenated separately from the UID list before `set_weights` (`np.concatenate([scores_a, scores_b])`, `torch.cat(...)`, `[*weights_a, *weights_b]`, `weights.extend(extra_weights)`), INC028 weights/scores repeated separately from the UID list before `set_weights` (`np.tile(scores, 2)`, `np.repeat(weights, 2)`, `scores.repeat(2)`, `list(weights) * 2`), INC029 weights/scores cyclically shifted separately from the UID list before `set_weights` (`np.roll(scores, 1)`, `torch.roll(weights, 1)`, `scores.roll(1)`), INC030 weights/scores cumulatively summed separately from the UID list before `set_weights` (`np.cumsum(scores)`, `torch.cumsum(weights, dim=0)`, `scores.cumsum(0)`), INC031 weights/scores cumulatively multiplied separately from the UID list before `set_weights` (`np.cumprod(scores)`, `torch.cumprod(weights, dim=0)`, `scores.cumprod(0)`), INC032 weights/scores differenced separately from the UID list before `set_weights` (`np.diff(scores)`, `torch.diff(weights, dim=0)`, `scores.diff()`), INC033 argsort permutation indices sent as weights to `set_weights` (`np.argsort(scores)`, `torch.argsort(weights)`, `scores.argsort()`), INC034 weights/scores replaced by their gradient separately from the UID list before `set_weights` (`np.gradient(scores)`, `numpy.gradient(weights, axis=0)`), INC035 argpartition permutation indices sent as weights to `set_weights` (`np.argpartition(scores, 2)`, `scores.argpartition(2)`), INC036 partially permuted partition values sent as weights to `set_weights` (`np.partition(scores, kth)`), INC037 qualifying-miner nonzero indices sent as weights to `set_weights` (`np.flatnonzero(scores > 0)`, `np.nonzero(scores)[0]`, `np.argwhere(scores > 0).flatten()`, `torch.nonzero(scores).flatten()`), INC038 bin/rank indices sent as weights to `set_weights` (`np.digitize(scores, bins)`, `np.searchsorted(sorted_scores, scores)`, `torch.bucketize(scores, boundaries)`), INC039 per-bin/per-value counts sent as weights to `set_weights` (`np.bincount(tiers)`, `np.histogram(scores, bins=10)[0]`, `torch.histc(scores, bins=10)`), INC040 weights/scores convolved/correlated with a kernel separately from the UID list before `set_weights` (`np.convolve(scores, kernel, mode='same')`, `np.correlate(scores, kernel, mode='valid')`, `signal.convolve(scores, kernel)`), INC041 weights/scores interpolated at query points separately from the UID list before `set_weights` (`np.interp(grid, xp, scores)`, `np.interp(np.arange(n), xp, scores)`; mapping each miner's own score through a calibration curve, `np.interp(scores, knots, curve)`, is not flagged), INC042 weights/scores replaced by their FFT magnitude separately from the UID list before `set_weights` (`np.abs(np.fft.rfft(scores))`; an FFT only for analysis, one value per miner from that miner's own history, and the inverse transform `np.fft.irfft(...)` back to the miner domain are not flagged), INC043 weights/scores replaced by their DCT coefficients separately from the UID list before `set_weights` (`np.abs(scipy.fft.dct(scores))`; a DCT only for analysis, one value per miner from that miner's own history, and the inverse transform `scipy.fft.idct(...)` back to the miner domain are not flagged), INC044 weights/scores replaced by their DST coefficients separately from the UID list before `set_weights` (`np.abs(scipy.fft.dst(scores))`; a DST only for analysis, one value per miner from that miner's own history, and the inverse transform `scipy.fft.idst(...)` back to the miner domain are not flagged), INC045 weights/scores replaced by their HFFT Hermitian spectrum separately from the UID list before `set_weights` (`np.abs(np.fft.hfft(scores))`; an HFFT only for analysis, one value per miner from that miner's own history, and the inverse transform `np.fft.ihfft(...)` back to the miner domain are not flagged), INC046 weights/scores replaced by their n-dimensional DCT/DST coefficients separately from the UID list before `set_weights` (`np.abs(scipy.fft.dctn(scores))`; a DCTN/DSTN only for analysis, one value per miner from that miner's own history, and the inverse transform `scipy.fft.idctn(...)`/`idstn(...)` back to the miner domain are not flagged), INC047 weights/scores replaced by their two-dimensional FFT coefficients separately from the UID list before `set_weights` (`np.abs(np.fft.fft2(scores))`; an FFT2/RFFT2 only for analysis, one value per miner from that miner's own history, and the inverse transform `np.fft.ifft2(...)`/`irfft2(...)` back to the miner domain are not flagged), INC048 weights/scores replaced by their n-dimensional FFT coefficients separately from the UID list before `set_weights` (`np.abs(np.fft.fftn(scores))`; an FFTN/RFFTN only for analysis, one value per miner from that miner's own history, and the inverse transform `np.fft.ifftn(...)`/`irfftn(...)` back to the miner domain are not flagged), INC049 weights/scores replaced by their Hilbert analytic-signal envelope separately from the UID list before `set_weights` (`np.abs(scipy.signal.hilbert(scores))`; a Hilbert transform only for analysis, one value per miner from that miner's own history, and the real component `scipy.signal.hilbert(scores).real` (the original signal itself) are not flagged), INC050 weights/scores replaced by their Welch/periodogram power spectral density separately from the UID list before `set_weights` (`scipy.signal.welch(scores)[1]`, or the second element of an unpacked `freqs, psd = scipy.signal.welch(scores)`; a PSD only for analysis, one value per miner from that miner's own history, and the frequency axis element `scipy.signal.welch(scores)[0]` are not flagged), INC051 weights/scores replaced by their cross-spectral density/coherence against a second series separately from the UID list before `set_weights` (`scipy.signal.csd(scores, baseline)[1]`, or the second element of an unpacked `freqs, csd = scipy.signal.csd(scores, baseline)`; a cross-spectrum only for analysis, one value per miner from that miner's own histories, and the frequency axis element `scipy.signal.csd(scores, baseline)[0]` are not flagged), INC052 weights/scores replaced by their spectrogram separately from the UID list before `set_weights` (`scipy.signal.spectrogram(scores)[2]`, or the third element of an unpacked `freqs, times, sxx = scipy.signal.spectrogram(scores)`; a spectrogram only for analysis, one value per miner from that miner's own history, and the frequency/time axis elements `scipy.signal.spectrogram(scores)[0]`/`[1]` are not flagged), INC053 weights/scores detrended separately from the UID list before `set_weights` (`scipy.signal.detrend(scores)`; detrending only for analysis and one value per miner from that miner's own history are not flagged), INC054 weights/scores filtered/smoothed separately from the UID list before `set_weights` (`scipy.signal.lfilter(b, a, scores)`, `filtfilt`, `savgol_filter(scores, 5, 2)`; filtering only for analysis and one value per miner from that miner's own history are not flagged), INC055 weights/scores resampled separately from the UID list before `set_weights` (`scipy.signal.resample(scores, num)`, `resample_poly(scores, up, down)`; resampling only for analysis and one value per miner from that miner's own history are not flagged), INC056 weights/scores decimated separately from the UID list before `set_weights` (`scipy.signal.decimate(scores, q)`; decimation only for analysis and one value per miner from that miner's own history are not flagged), INC057 weights/scores median-filtered separately from the UID list before `set_weights` (`scipy.signal.medfilt(scores, 3)`; median filtering only for analysis and one value per miner from that miner's own history are not flagged), INC058 weights/scores Wiener-filtered separately from the UID list before `set_weights` (`scipy.signal.wiener(scores, 3)`; Wiener filtering only for analysis and one value per miner from that miner's own history are not flagged), INC059 weights/scores Gaussian-smoothed separately from the UID list before `set_weights` (`scipy.ndimage.gaussian_filter1d(scores, 1)`; Gaussian smoothing only for analysis and one value per miner from that miner's own history are not flagged), INC060 weights/scores uniform-filtered separately from the UID list before `set_weights` (`scipy.ndimage.uniform_filter1d(scores, 3)`; uniform filtering only for analysis and one value per miner from that miner's own history are not flagged), INC061 weights/scores maximum-filtered separately from the UID list before `set_weights` (`scipy.ndimage.maximum_filter1d(scores, 3)`; maximum filtering only for analysis and one value per miner from that miner's own history are not flagged), INC062 weights/scores minimum-filtered separately from the UID list before `set_weights` (`scipy.ndimage.minimum_filter1d(scores, 3)`; minimum filtering only for analysis and one value per miner from that miner's own history are not flagged), INC063 weights/scores percentile-filtered separately from the UID list before `set_weights` (`scipy.ndimage.percentile_filter(scores, 75, size=3)`; percentile filtering only for analysis and one value per miner from that miner's own history are not flagged), INC064 weights/scores rank-filtered separately from the UID list before `set_weights` (`scipy.ndimage.rank_filter(scores, 1, size=3)`; rank filtering only for analysis and one value per miner from that miner's own history are not flagged), INC065 weights/scores generic-filtered separately from the UID list before `set_weights` (`scipy.ndimage.generic_filter1d(scores, fn, 3)`; generic filtering only for analysis and one value per miner from that miner's own history are not flagged), INC066 weights/scores grey-eroded separately from the UID list before `set_weights` (`scipy.ndimage.grey_erosion(scores, size=3)`; grey erosion only for analysis and one value per miner from that miner's own history are not flagged), INC067 weights/scores grey-dilated separately from the UID list before `set_weights` (`scipy.ndimage.grey_dilation(scores, size=3)`; grey dilation only for analysis and one value per miner from that miner's own history are not flagged), INC068 weights/scores grey-opened separately from the UID list before `set_weights` (`scipy.ndimage.grey_opening(scores, size=3)`; grey opening only for analysis and one value per miner from that miner's own history are not flagged), INC069 weights/scores grey-closed separately from the UID list before `set_weights` (`scipy.ndimage.grey_closing(scores, size=3)`; grey closing only for analysis and one value per miner from that miner's own history are not flagged), INC070 weights/scores morphological-gradient transformed separately from the UID list before `set_weights` (`scipy.ndimage.morphological_gradient(scores, size=3)`; morphological gradient only for analysis and one value per miner from that miner's own history are not flagged), INC071 weights/scores n-d median-filtered separately from the UID list before `set_weights` (`scipy.ndimage.median_filter(scores, size=3)`; n-d median filtering only for analysis and one value per miner from that miner's own history are not flagged), INC072 weights/scores n-d generic-filtered separately from the UID list before `set_weights` (`scipy.ndimage.generic_filter(scores, fn, size=3)`; n-d generic filtering only for analysis and one value per miner from that miner's own history are not flagged), INC073 weights/scores n-d Gaussian-filtered separately from the UID list before `set_weights` (`scipy.ndimage.gaussian_filter(scores, 1)`; n-d Gaussian filtering only for analysis and one value per miner from that miner's own history are not flagged), INC074 weights/scores n-d uniform-filtered separately from the UID list before `set_weights` (`scipy.ndimage.uniform_filter(scores, size=3)`; n-d uniform filtering only for analysis and one value per miner from that miner's own history are not flagged), INC075 weights/scores n-d maximum-filtered separately from the UID list before `set_weights` (`scipy.ndimage.maximum_filter(scores, size=3)`; n-d maximum filtering only for analysis and one value per miner from that miner's own history are not flagged), INC076 weights/scores n-d minimum-filtered separately from the UID list before `set_weights` (`scipy.ndimage.minimum_filter(scores, size=3)`; n-d minimum filtering only for analysis and one value per miner from that miner's own history are not flagged), INC077 weights/scores Gaussian-Laplace transformed separately from the UID list before `set_weights` (`scipy.ndimage.gaussian_laplace(scores, sigma=1)`; Gaussian Laplace only for analysis and one value per miner from that miner's own history are not flagged), INC078 weights/scores Gaussian gradient-magnitude transformed separately from the UID list before `set_weights` (`scipy.ndimage.gaussian_gradient_magnitude(scores, sigma=1)`; Gaussian gradient magnitude only for analysis and one value per miner from that miner's own history are not flagged), INC079 weights/scores plain Laplace transformed separately from the UID list before `set_weights` (`scipy.ndimage.laplace(scores)`; plain Laplace only for analysis and one value per miner from that miner's own history are not flagged), INC080 weights/scores Sobel transformed separately from the UID list before `set_weights` (`scipy.ndimage.sobel(scores)`; Sobel only for analysis and one value per miner from that miner's own history are not flagged), INC081 weights/scores Prewitt transformed separately from the UID list before `set_weights` (`scipy.ndimage.prewitt(scores)`; Prewitt only for analysis and one value per miner from that miner's own history are not flagged), INC082 weights/scores spline-filter transformed separately from the UID list before `set_weights` (`scipy.ndimage.spline_filter(scores)`; spline filter only for analysis and one value per miner from that miner's own history are not flagged), INC083 weights/scores 1-D spline-filter transformed separately from the UID list before `set_weights` (`scipy.ndimage.spline_filter1d(scores)`; 1-D spline filter only for analysis, order 0/1 identity, and one value per miner from that miner's own history are not flagged), INC084 weights/scores 1-D correlate transformed separately from the UID list before `set_weights` (`scipy.ndimage.correlate1d(scores, kernel)`; 1-D correlate only for analysis, an identity kernel, and one value per miner from that miner's own history are not flagged), INC085 weights/scores 1-D convolve transformed separately from the UID list before `set_weights` (`scipy.ndimage.convolve1d(scores, kernel)`; 1-D convolve only for analysis, an identity kernel, and one value per miner from that miner's own history are not flagged), INC086 weights/scores n-d correlate transformed separately from the UID list before `set_weights` (`scipy.ndimage.correlate(scores, kernel)`; n-d correlate only for analysis, an identity kernel, and one value per miner from that miner's own history are not flagged), INC087 weights/scores n-d convolve transformed separately from the UID list before `set_weights` (`scipy.ndimage.convolve(scores, kernel)`; n-d convolve only for analysis, an identity kernel, and one value per miner from that miner's own history are not flagged), INC088 weights/scores n-d shift transformed separately from the UID list before `set_weights` (`scipy.ndimage.shift(scores, 1)`; n-d shift only for analysis, an identity shift of 0, and one value per miner from that miner's own history are not flagged), INC089 weights/scores n-d zoom transformed separately from the UID list before `set_weights` (`scipy.ndimage.zoom(scores, 2)`; n-d zoom only for analysis, an identity zoom of 1, and one value per miner from that miner's own history are not flagged), INC090 weights/scores map-coordinates sampled separately from the UID list before `set_weights` (`scipy.ndimage.map_coordinates(scores, coords)`; map-coordinates only for analysis and one value per miner from that miner's own history are not flagged), INC091 weights/scores affine transformed separately from the UID list before `set_weights` (`scipy.ndimage.affine_transform(scores, matrix)`; affine transform only for analysis, the provable `[[1]]` identity, and one value per miner from that miner's own history are not flagged), INC092 weights/scores geometric transformed separately from the UID list before `set_weights` (`scipy.ndimage.geometric_transform(scores, mapping)`; geometric transform only for analysis and one value per miner from that miner's own history are not flagged), INC093 weights/scores fourier shifted separately from the UID list before `set_weights` (`scipy.ndimage.fourier_shift(scores, 1)`; fourier shift only for analysis, a literal zero shift, the magnitude `np.abs(scipy.ndimage.fourier_shift(scores, 1))` (provably each miner's own |score|), and one value per miner from that miner's own history are not flagged), INC094 weights/scores fourier-gaussian damped separately from the UID list before `set_weights` (`scipy.ndimage.fourier_gaussian(scores, 1)`; fourier gaussian only for analysis, a literal zero sigma, and one value per miner from that miner's own history are not flagged), INC095 weights/scores fourier-uniform scaled separately from the UID list before `set_weights` (`scipy.ndimage.fourier_uniform(scores, 1)`; fourier uniform only for analysis and one value per miner from that miner's own history are not flagged, a literal zero size still fires), INC096 weights/scores fourier-ellipsoid scaled separately from the UID list before `set_weights` (`scipy.ndimage.fourier_ellipsoid(scores, 1)`; fourier ellipsoid only for analysis, a literal zero size, and one value per miner from that miner's own history are not flagged), INC097 weights/scores distance-transform-edt transformed separately from the UID list before `set_weights` (`scipy.ndimage.distance_transform_edt(scores)`; distance transform edt only for analysis, the bare `return_indices=True` tuple/indices array, and one value per miner from that miner's own history are not flagged), INC098 weights/scores morphological-laplace transformed separately from the UID list before `set_weights` (`scipy.ndimage.morphological_laplace(scores, size=3)`; morphological laplace only for analysis, a degenerate size=1/centre-only-footprint/length-1-structure zero vector, and one value per miner from that miner's own history are not flagged) |
| config | 20% | CFG001 hardcoded netuid, CFG002 hardcoded axon port, CFG003 env read without example config, CFG004 committed `.env`, CFG005 unpinned dependencies, CFG006 magic-number timing literals, CFG007 HTTP call without timeout |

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
python3 -m unittest discover -s tests   # 306 tests, stdlib only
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
