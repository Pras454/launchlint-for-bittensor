"""Config rules (CFG): hardcoded network identity and unsafe config.

A subnet that hardcodes its netuid or axon port breaks the moment it
moves from testnet to mainnet or shares a host; a committed .env
leaks whatever it held.
"""
import ast
import re

from ..models import Finding

CAT = "config"
CONFIG_PATH = re.compile(r"(environ|getenv|argparse|add_argument|config\.)")


def check(ctx):
    findings = []
    reads_env = False
    for f in ctx.py_files:
        if f.is_test:
            continue
        has_config_path = bool(CONFIG_PATH.search(f.code_text))
        if re.search(r"(environ|getenv)", f.code_text):
            reads_env = True
        if f.tree is None:
            continue
        for node in ast.walk(f.tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, (int, float)):
                for target in node.targets:
                    name = getattr(target, "id", getattr(target, "attr", "")).lower()
                    if name == "netuid" and not has_config_path:
                        findings.append(Finding(CAT, "CFG001", "high", f.rel_path, node.lineno,
                            "netuid is hardcoded as a numeric literal with no config/env path in the file.",
                            "Read netuid from CLI arguments or environment config."))
                    if name in ("port", "axon_port") and not has_config_path:
                        findings.append(Finding(CAT, "CFG002", "medium", f.rel_path, node.lineno,
                            "Axon port is hardcoded with no config/env path in the file.",
                            "Make the port configurable via CLI arguments or environment."))
            if isinstance(node, ast.Call):
                fname = getattr(node.func, "id", getattr(node.func, "attr", ""))
                literal_args = [a for a in node.args if isinstance(a, ast.Constant)
                                and isinstance(a.value, (int, float))]
                literal_kwargs = [kw for kw in node.keywords if kw.arg in ("timeout", "interval")
                                  and isinstance(kw.value, ast.Constant)
                                  and isinstance(kw.value.value, (int, float))]
                if (fname == "sleep" and literal_args) or literal_kwargs:
                    findings.append(Finding(CAT, "CFG006", "low", f.rel_path, node.lineno,
                        "Magic-number timeout/interval literal inline in a call.",
                        "Collect timing values into named constants or config."))
                # CFG007: a module-level requests/httpx call with no
                # timeout waits forever by default (requests) -- one hung
                # ground-truth/API endpoint stalls the whole validator
                # epoch loop. Distinct from INC004 (dendrite query
                # timeout) and CFG006 (magic-number literals). Narrow
                # anti-false-positive: only requests./httpx. receivers
                # (a Session/Client may carry a default timeout set at
                # construction), an explicit timeout= value counts as
                # safe, timeout=None is still flagged (it disables the
                # timeout), and **kwargs is not flagged because the
                # timeout may be inside it.
                receiver = getattr(getattr(node.func, "value", None), "id", "")
                if receiver in ("requests", "httpx") and fname in (
                        "get", "post", "put", "patch", "delete", "head",
                        "options", "request"):
                    has_kwargs_splat = any(kw.arg is None for kw in node.keywords)
                    timeout_kw = next(
                        (kw for kw in node.keywords if kw.arg == "timeout"), None)
                    timeout_disabled = timeout_kw is not None and isinstance(
                        timeout_kw.value, ast.Constant) and timeout_kw.value.value is None
                    if not has_kwargs_splat and (timeout_kw is None or timeout_disabled):
                        findings.append(Finding(CAT, "CFG007", "medium", f.rel_path, node.lineno,
                            "HTTP call via requests/httpx has no timeout; the default waits indefinitely, so one hung endpoint can stall the neuron loop.",
                            "Pass an explicit timeout (e.g. timeout=10) on every HTTP call."))
    if reads_env and not ctx.has_path(".env.example", "config.example.py", "config.example.toml"):
        findings.append(Finding(CAT, "CFG003", "medium", ".", 0,
            "Code reads environment variables but no .env.example/config example documents them.",
            "Ship an example config with names only, no secret values."))
    if ctx.has_path(".env"):
        findings.append(Finding(CAT, "CFG004", "medium", ".env", 0,
            "A .env file is committed in the repo (contents not read into the report).",
            "Remove it, replace with .env.example, and rotate any values it held."))
    req = ctx.find_file("requirements.txt")
    if req is not None:
        for idx, line in enumerate(req.lines, start=1):
            stripped = line.strip()
            if stripped and not stripped.startswith(("#", "-")) and "==" not in stripped:
                findings.append(Finding(CAT, "CFG005", "low", "requirements.txt", idx,
                    f"Dependency '{stripped.split()[0]}' is not version-pinned.",
                    "Pin versions with == for reproducible installs."))
    return findings
