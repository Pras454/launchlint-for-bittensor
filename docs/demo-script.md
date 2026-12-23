# Demo video script (English, ~2 minutes)

All narration and on-screen text in English. Record a terminal at a
readable font size; no live chain or wallet is shown or claimed.

1. **Hook (0:00–0:15)** — "Your subnet can fail before it ever reaches
   testnet: a committed mnemonic, a validator that never sets weights,
   a hardcoded netuid. LaunchLint for Bittensor catches those in CI, in one
   command." On screen: title + `python3 -m preflight check`.
2. **Bad fixture (0:15–0:50)** — Run
   `python3 -m preflight check fixtures/bad-subnet`. Show FAIL, score
   22.9, 2 critical findings. Scroll: SEC001 mnemonic literal (value
   redacted), SEC002 committed wallet file, INC012 unchecked `set_weights` result, INC013 no non-finite weight guard, INC014 no non-negative weight guard, INC015 no all-zero weight guard, INC016 no UID/weight length guard, INC017 no duplicate-UID guard, INC018 no UID range guard, INC019 float-risk UIDs with no integer conversion, INC020 set_weights netuid mismatch against the scored config, INC021 per-UID set_weights in a loop, INC022 weights sorted separately from UIDs, INC023 weights shuffled/reversed separately from UIDs, INC024 weights sliced/padded/deleted separately from UIDs, INC025 weights filtered separately from UIDs, INC026 weights deduplicated separately from UIDs, INC027 weights from two vectors concatenated separately from UIDs, INC028 weights repeated separately from UIDs, INC029 weights cyclically shifted separately from UIDs, INC030 weights cumulatively summed separately from UIDs, INC031 weights cumulatively multiplied separately from UIDs, INC032 weights differenced separately from UIDs, INC033 argsort indices sent as weights, INC034 weights replaced by their gradient separately from UIDs, INC035 argpartition indices sent as weights, INC036 partitioned values sent as weights, INC037 nonzero indices sent as weights, INC038 bin indices sent as weights, INC039 per-bin counts sent as weights, INC040 kernel-convolved weights sent as weights, INC041 interpolated weights sent as weights, INC042 FFT-magnitude weights sent as weights, INC043 DCT-coefficient weights sent as weights, INC044 DST-coefficient weights sent as weights, INC045 HFFT-spectrum weights sent as weights, INC046 DCTN/DSTN-coefficient weights sent as weights, INC047 FFT2/RFFT2-coefficient weights sent as weights, INC048 FFTN/RFFTN-coefficient weights sent as weights, INC049 Hilbert-envelope weights sent as weights, INC050 Welch/periodogram-PSD weights sent as weights, INC051 cross-spectral/coherence weights sent as weights, INC052 spectrogram weights sent as weights, INC053 detrended weights sent as weights, INC054 filtered/smoothed weights sent as weights, INC055 resampled weights sent as weights, INC056 decimated weights sent as weights, INC057 median-filtered weights sent as weights, INC058 Wiener-filtered weights sent as weights, INC059 Gaussian-smoothed weights sent as weights, INC060 uniform-filtered weights sent as weights, INC061 maximum-filtered weights sent as weights, INC062 minimum-filtered weights sent as weights, INC063 percentile-filtered weights sent as weights, INC064 rank-filtered weights sent as weights, INC065 generic-filtered weights sent as weights, INC066 grey-eroded weights sent as weights, INC067 grey-dilated weights sent as weights, INC068 grey-opened weights sent as weights, INC069 grey-closed weights sent as weights, INC070 morphological-gradient weights sent as weights, INC071 n-d median-filtered weights sent as weights, INC072 n-d generic-filtered weights sent as weights, INC073 n-d Gaussian-filtered weights sent as weights, INC074 n-d uniform-filtered weights sent as weights, INC075 n-d maximum-filtered weights sent as weights, INC076 n-d minimum-filtered weights sent as weights, INC077 Gaussian-Laplace weights sent as weights, INC078 Gaussian gradient-magnitude weights sent as weights, INC079 plain Laplace weights sent as weights, INC080 Sobel weights sent as weights, INC081 Prewitt weights sent as weights, INC082 spline-filter weights sent as weights, INC083 1-D spline-filter weights sent as weights, INC084 1-D correlate weights sent as weights, INC085 1-D convolve weights sent as weights, INC086 n-d correlate weights sent as weights, INC087 n-d convolve weights sent as weights, INC088 n-d shift weights sent as weights, INC089 n-d zoom weights sent as weights, INC090 map-coordinates weights sent as weights, INC091 affine-transform weights sent as weights,
   CFG001 hardcoded netuid. "Every finding has a file, a line, and a
   fix — and secrets are never printed."
3. **Fix and re-run (0:50–1:20)** — Remove the `.env` and wallet file,
   add a `.gitignore`, re-run: score rises live. "The score moves as
   you fix real blockers — and one critical always fails the gate, no
   matter the average."
4. **Good fixture (1:20–1:40)** — Run
   `python3 -m preflight check fixtures/good-subnet`: PASS, 100/100,
   exit code 0. Show `--format json` briefly for CI tooling.
5. **CI gate + close (1:40–2:00)** — Show the GitHub Action snippet
   and job-summary report. "Zero dependencies, offline, MIT.
   LaunchLint for Bittensor: the pre-launch lint gate for subnet
   repos."
