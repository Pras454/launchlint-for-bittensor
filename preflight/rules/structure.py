"""Structure rules (STR): does the repo look like a launchable subnet?

Rooted in the official Bittensor subnet template layout: a miner
entrypoint, a validator entrypoint, and an explicit protocol/synapse
definition shared by both.
"""
import ast
import os

from ..models import Finding

CAT = "structure"


def _has_neuron(ctx, keyword):
    for path in ctx.all_paths:
        name = os.path.basename(path).lower()
        if name.endswith(".py") and keyword in name:
            return True
    for f in ctx.py_files:
        if f.tree is None:
            continue
        for node in ast.walk(f.tree):
            if isinstance(node, ast.ClassDef) and keyword in node.name.lower():
                return True
    return False


def check(ctx):
    findings = []
    if not _has_neuron(ctx, "miner"):
        findings.append(Finding(CAT, "STR001", "critical", ".", 0,
            "No miner entrypoint found (no *miner*.py file or Miner class).",
            "Add a miner entrypoint following the Bittensor subnet template (e.g. neurons/miner.py)."))
    if not _has_neuron(ctx, "validator"):
        findings.append(Finding(CAT, "STR002", "critical", ".", 0,
            "No validator entrypoint found (no *validator*.py file or Validator class).",
            "Add a validator entrypoint following the Bittensor subnet template (e.g. neurons/validator.py)."))
    has_protocol = False
    for f in ctx.py_files:
        if f.tree is None:
            continue
        for node in ast.walk(f.tree):
            if isinstance(node, ast.ClassDef):
                bases = [getattr(b, "attr", getattr(b, "id", "")) for b in node.bases]
                if "synapse" in node.name.lower() or "protocol" in node.name.lower() or \
                        any("synapse" in b.lower() or "protocol" in b.lower() for b in bases):
                    has_protocol = True
    if not has_protocol:
        findings.append(Finding(CAT, "STR003", "high", ".", 0,
            "No protocol/synapse definition found; miners and validators need an explicit request/response contract.",
            "Define a protocol class (e.g. class MySynapse(bt.Synapse)) with typed fields."))
    for f in ctx.py_files:
        if f.syntax_error is not None:
            findings.append(Finding(CAT, "STR004", "medium", f.rel_path,
                f.syntax_error.lineno or 0,
                "Python file fails to parse; it cannot run as committed.",
                "Fix the syntax error before deploying."))
    if not ctx.has_path("requirements.txt", "pyproject.toml", "setup.py", "Pipfile"):
        findings.append(Finding(CAT, "STR005", "medium", ".", 0,
            "No dependency declaration (requirements.txt / pyproject.toml) found.",
            "Declare dependencies so installs are reproducible."))
    if not any(os.path.basename(p).lower().startswith("readme") for p in ctx.all_paths):
        findings.append(Finding(CAT, "STR006", "low", ".", 0,
            "No README found.",
            "Add a README with setup and run instructions."))
    return findings
