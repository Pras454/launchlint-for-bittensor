"""Security rules (SEC): committed secrets and unsafe patterns.

Secret values are never copied into findings — only the location and
the kind of pattern, so reports are safe to share. Placeholder values,
comments, and test/fixture paths are guarded against false positives.
"""
import ast
import os
import re

from ..models import Finding

CAT = "security"
PLACEHOLDERS = {"", "xxx", "your-key-here", "your_key_here", "changeme", "placeholder", "example", "test", "none", "null"}
SECRET_LABEL = re.compile(r"(mnemonic|seed[_\s]?phrase|private[_\s]?key|coldkey|hotkey)", re.I)
KEY_LABEL = re.compile(r"(api[_\s]?key|access[_\s]?token|auth[_\s]?token|secret|password)", re.I)
KEY_SHAPE = re.compile(r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})")
AXON_GUARD = re.compile(r"\b(blacklist|whitelist|allowlist)\b", re.I)
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}
HTTP_RECEIVERS = ("requests", "httpx", "session", "client")


def _string_assignments(f):
    """Yield (line, target_name, string_value) for simple assignments."""
    if f.tree is None:
        return
    for node in ast.walk(f.tree):
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for target in targets:
                name = getattr(target, "id", getattr(target, "attr", ""))
                yield node.lineno, name, value.value


def _is_mnemonic_shaped(value):
    words = value.strip().lower().split()
    return len(words) in (12, 24) and all(w.isalpha() and 3 <= len(w) <= 8 for w in words)


def _axon_serve_lines(f):
    """Lines where an axon is attached/served (``axon.attach(...)``,
    ``self.axon.serve(...)``, ``bt.axon(...).attach(...)``)."""
    lines = []
    if f.tree is None:
        return lines
    for node in ast.walk(f.tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if getattr(func, "attr", "") not in ("attach", "serve"):
            continue
        receiver_names = [
            getattr(n, "id", getattr(n, "attr", ""))
            for n in ast.walk(func.value)
        ]
        if any("axon" in name.lower() for name in receiver_names):
            lines.append(node.lineno)
    return lines


def _is_http_call(func):
    """True for HTTP-client-shaped calls (``requests.get(...)``,
    ``session.post(...)``, ``httpx.request(...)``), so a ``verify=False``
    argument on some unrelated API is not flagged as disabled TLS."""
    fname = getattr(func, "attr", getattr(func, "id", ""))
    if fname not in HTTP_METHODS:
        return False
    receiver_names = [
        getattr(n, "id", getattr(n, "attr", "")).lower()
        for n in ast.walk(getattr(func, "value", func))
    ]
    return any(any(h in name for h in HTTP_RECEIVERS) for name in receiver_names)


def check(ctx):
    findings = []
    for f in ctx.py_files:
        if f.is_test:
            continue
        for line, name, value in _string_assignments(f):
            if value.strip().lower() in PLACEHOLDERS or len(value) < 8:
                continue
            if SECRET_LABEL.search(name) or _is_mnemonic_shaped(value):
                findings.append(Finding(CAT, "SEC001", "critical", f.rel_path, line,
                    "Possible mnemonic/seed/private-key literal committed in source (value redacted).",
                    "Move it to the wallet or an environment variable and rotate it; never commit it."))
            elif KEY_LABEL.search(name) or KEY_SHAPE.search(value):
                findings.append(Finding(CAT, "SEC003", "high", f.rel_path, line,
                    "Hardcoded API key/token literal in source (value redacted).",
                    "Read it from an environment variable instead."))
        if f.tree is None:
            continue
        for node in ast.walk(f.tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = getattr(func, "id", getattr(func, "attr", ""))
            if fname in ("eval", "exec") or (
                fname == "loads" and getattr(getattr(func, "value", None), "id", "") == "pickle"
            ):
                findings.append(Finding(CAT, "SEC004", "high", f.rel_path, node.lineno,
                    f"Unsafe dynamic execution/deserialization via {fname}().",
                    "Use a safe parser (json, ast.literal_eval) for external data."))
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    findings.append(Finding(CAT, "SEC005", "medium", f.rel_path, node.lineno,
                        "subprocess call with shell=True.",
                        "Pass an argument list without a shell."))
            # SEC009: TLS verification switched off on an HTTP call (or an
            # unverified SSL context) lets a man-in-the-middle feed this
            # neuron fake ground-truth/scoring data or steal credentials
            # sent with the request. AST-based, so comments/docstrings and
            # verify=False on non-HTTP APIs are not flagged.
            tls_off = fname == "_create_unverified_context" or (
                _is_http_call(func)
                and any(
                    kw.arg == "verify"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is False
                    for kw in node.keywords
                )
            )
            if tls_off:
                findings.append(Finding(CAT, "SEC009", "high", f.rel_path, node.lineno,
                    "TLS certificate verification is disabled (verify=False or unverified SSL context); a man-in-the-middle can feed this neuron fake data.",
                    "Remove verify=False to keep default verification, or pin a CA bundle with verify='/path/to/ca.pem'."))
            # SEC010: torch.load() without an explicit weights_only=True.
            # Checkpoints in a subnet routinely come from untrusted miners
            # or remote URLs; a pickle-based checkpoint can execute
            # arbitrary code on load (the default on older PyTorch), so
            # the safe mode must be pinned explicitly, not inherited from
            # whichever torch version happens to be installed. AST-based:
            # json.load()/yaml.safe_load() and weights_only=True are safe.
            receiver_names = [
                getattr(n, "id", getattr(n, "attr", ""))
                for n in ast.walk(getattr(func, "value", func))
            ]
            if fname == "load" and "torch" in receiver_names:
                weights_only_safe = any(
                    kw.arg == "weights_only"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                if not weights_only_safe:
                    findings.append(Finding(CAT, "SEC010", "high", f.rel_path, node.lineno,
                        "torch.load() without explicit weights_only=True; an untrusted checkpoint can execute arbitrary code via pickle on load.",
                        "Pass weights_only=True (and load state_dicts, not whole pickled models), or verify the checkpoint hash/signature before loading."))
    for path in ctx.all_paths:
        parts = path.lower().split("/")
        name = parts[-1]
        if ".bittensor" in parts or (
            any(k in name for k in ("wallet", "hotkey", "coldkey"))
            and not name.endswith((".py", ".md", ".txt", ".example"))
        ):
            findings.append(Finding(CAT, "SEC002", "critical", path, 0,
                "Wallet/key material appears to be committed in the repo (contents not read).",
                "Remove it from the repo, add it to .gitignore, and rotate the key."))
    gitignore = ctx.find_file(".gitignore")
    if gitignore is None:
        findings.append(Finding(CAT, "SEC006", "medium", ".gitignore", 0,
            "No .gitignore found; .env and wallet files can be committed by accident.",
            "Add a .gitignore covering .env, *.wallet, and .bittensor/."))
    else:
        text = gitignore.text
        missing = [p for p in (".env", "wallet", ".bittensor") if p not in text]
        if missing:
            findings.append(Finding(CAT, "SEC006", "medium", ".gitignore", 0,
                f".gitignore does not cover: {', '.join(missing)}.",
                "Add patterns for .env, *.wallet, and .bittensor/."))
    for f, line, text in ctx.search(r"http://(?!localhost|127\.0\.0\.1)", skip_tests=True):
        if text.strip().startswith("#"):
            continue
        findings.append(Finding(CAT, "SEC007", "low", f.rel_path, line,
            "Plain http:// URL (non-localhost) in code/config.",
            "Use https:// for remote endpoints."))
    # SEC008: an axon served with no blacklist/allowlist pattern anywhere
    # in the repo accepts queries from any hotkey, registered or not, so
    # anyone can spam the miner and burn its compute. Only fires when an
    # axon attach/serve call actually exists, so repos that serve through
    # a base class elsewhere are not flagged on absence alone.
    guard_found = any(
        AXON_GUARD.search(f.code_text) for f in ctx.py_files if not f.is_test
    )
    if not guard_found:
        for f in ctx.py_files:
            if f.is_test:
                continue
            serve_lines = _axon_serve_lines(f)
            if serve_lines:
                findings.append(Finding(CAT, "SEC008", "medium", f.rel_path,
                    min(serve_lines),
                    "Miner axon is attached/served but no blacklist/allowlist pattern was found in the repo; any hotkey can query this miner.",
                    "Attach a blacklist_fn that only accepts registered validators (e.g. metagraph-registered hotkeys above a stake threshold)."))
    return findings
