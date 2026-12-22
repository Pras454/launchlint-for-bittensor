"""Core data models for LaunchLint for Bittensor."""
from dataclasses import dataclass, field

SEVERITIES = ("critical", "high", "medium", "low")


@dataclass(frozen=True)
class Finding:
    category: str
    rule_id: str
    severity: str
    file: str
    line: int
    message: str
    suggestion: str

    def to_dict(self):
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "message": self.message,
            "suggestion": self.suggestion,
        }


@dataclass
class CategoryScore:
    name: str
    score: float
    findings: list = field(default_factory=list)


@dataclass
class Report:
    target: str
    version: str
    score: float
    grade: str
    verdict: str
    fail_under: float
    categories: list = field(default_factory=list)
    skipped_categories: list = field(default_factory=list)

    @property
    def findings(self):
        out = []
        for cat in self.categories:
            out.extend(cat.findings)
        return out

    def summary(self):
        counts = {sev: 0 for sev in SEVERITIES}
        for finding in self.findings:
            counts[finding.severity] += 1
        return counts
