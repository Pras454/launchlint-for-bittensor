"""Deterministic readiness scoring.

Category score starts at 100. Penalties: critical -40, high -20,
medium -10, low -4. Repeated findings of the same rule cost full
penalty for the first three, half after that, so one repeated mistake
cannot flood the score. Total is the weighted mean of active
categories. Any critical finding fails the gate regardless of score:
a committed secret cannot be averaged away.
"""
from .models import CategoryScore, Report

WEIGHTS = {"structure": 0.25, "security": 0.30, "incentive": 0.25, "config": 0.20}
PENALTIES = {"critical": 40, "high": 20, "medium": 10, "low": 4}
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def grade_for(score):
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 50:
        return "D"
    return "E"


def category_score(findings):
    seen = {}
    penalty = 0.0
    for finding in findings:
        count = seen.get(finding.rule_id, 0)
        seen[finding.rule_id] = count + 1
        factor = 1.0 if count < 3 else 0.5
        penalty += PENALTIES[finding.severity] * factor
    return max(0.0, 100.0 - penalty)


def build_report(target, version, findings_by_category, fail_under=70, skipped=None):
    categories = []
    weighted = 0.0
    weight_total = 0.0
    for name in sorted(findings_by_category, key=lambda n: -WEIGHTS.get(n, 0)):
        findings = sorted(
            findings_by_category[name],
            key=lambda f: (SEVERITY_ORDER[f.severity], f.file, f.line, f.rule_id),
        )
        score = category_score(findings)
        categories.append(CategoryScore(name=name, score=score, findings=findings))
        weight = WEIGHTS.get(name, 0.0)
        weighted += score * weight
        weight_total += weight
    total = round(weighted / weight_total, 1) if weight_total else 0.0
    has_critical = any(f.severity == "critical" for c in categories for f in c.findings)
    verdict = "PASS" if total >= fail_under and not has_critical else "FAIL"
    return Report(
        target=target,
        version=version,
        score=total,
        grade=grade_for(total),
        verdict=verdict,
        fail_under=fail_under,
        categories=categories,
        skipped_categories=skipped or [],
    )
