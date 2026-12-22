"""Markdown and JSON report rendering. Findings never contain secret
values, only locations and pattern kinds, so reports are safe to post
on a pull request."""
import json


def render_json(report):
    data = {
        "tool": "launchlint-for-bittensor",
        "version": report.version,
        "target": report.target,
        "score": report.score,
        "grade": report.grade,
        "verdict": report.verdict,
        "fail_under": report.fail_under,
        "categories": [
            {
                "name": cat.name,
                "score": cat.score,
                "findings": [f.to_dict() for f in cat.findings],
            }
            for cat in report.categories
        ],
        "skipped_categories": report.skipped_categories,
        "summary": report.summary(),
    }
    return json.dumps(data, indent=2) + "\n"


def render_markdown(report):
    summary = report.summary()
    lines = [
        "# LaunchLint for Bittensor report",
        "",
        f"- Target: `{report.target}`",
        f"- Verdict: **{report.verdict}** (gate: score >= {report.fail_under:g} and no critical findings)",
        f"- Readiness score: **{report.score:g}/100** (grade {report.grade})",
        f"- Findings: {summary['critical']} critical, {summary['high']} high, "
        f"{summary['medium']} medium, {summary['low']} low",
        "",
        "| Category | Score | Findings |",
        "| --- | ---: | ---: |",
    ]
    for cat in report.categories:
        lines.append(f"| {cat.name} | {cat.score:g} | {len(cat.findings)} |")
    if report.skipped_categories:
        lines += ["", f"Skipped categories: {', '.join(report.skipped_categories)}"]
    for cat in report.categories:
        lines += ["", f"## {cat.name} — {cat.score:g}/100", ""]
        if not cat.findings:
            lines.append("No findings.")
            continue
        for f in cat.findings:
            location = f"{f.file}:{f.line}" if f.line else f.file
            lines.append(
                f"- **[{f.severity.upper()}] {f.rule_id}** `{location}` — {f.message} "
                f"_Fix: {f.suggestion}_"
            )
    lines += [
        "",
        "---",
        "Static checker, fixture-based demo: rules are heuristics over source "
        "patterns rooted in Bittensor subnet template conventions. A finding "
        "means the expected pattern was not found or a risky pattern was; it "
        "is not a live chain, testnet, or wallet check.",
        "",
    ]
    return "\n".join(lines)
