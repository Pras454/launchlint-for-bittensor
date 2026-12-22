"""Filesystem scanner: walks a subnet repo once and shares the result
with every rule. No network, no writes, deterministic order."""
import ast
import os

IGNORE_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", ".tox", "dist", "build"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".sh"}
MAX_FILE_BYTES = 512 * 1024


class SourceFile:
    def __init__(self, rel_path, text):
        self.rel_path = rel_path
        self.text = text
        self.lines = text.splitlines()
        self.tree = None
        self.syntax_error = None
        if rel_path.endswith(".py"):
            try:
                self.tree = ast.parse(text)
            except SyntaxError as exc:
                self.syntax_error = exc
        self.code_lines = self._code_lines()

    def _code_lines(self):
        """Lines with docstrings and full-line comments blanked, so a
        docstring merely mentioning set_weights does not count as
        calling it. Line numbers stay aligned with the original."""
        lines = list(self.lines)
        if self.tree is not None:
            for node in ast.walk(self.tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = getattr(node, "body", [])
                    if body and isinstance(body[0], ast.Expr) and \
                            isinstance(body[0].value, ast.Constant) and \
                            isinstance(body[0].value.value, str):
                        start = body[0].lineno - 1
                        end = (body[0].end_lineno or body[0].lineno)
                        for i in range(start, min(end, len(lines))):
                            lines[i] = ""
        return ["" if line.strip().startswith("#") else line for line in lines]

    @property
    def code_text(self):
        return "\n".join(self.code_lines)

    @property
    def is_test(self):
        parts = self.rel_path.replace("\\", "/").split("/")
        name = parts[-1].lower()
        return (
            any(p in ("tests", "test", "fixtures", "fixture") for p in parts[:-1])
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name == "conftest.py"
        )


class ScanContext:
    def __init__(self, root):
        self.root = root
        self.all_paths = []          # every relative path, posix style
        self.files = []              # SourceFile list (readable text)
        self._scan()

    def _scan(self):
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, self.root).replace(os.sep, "/")
                self.all_paths.append(rel)
                if os.path.islink(full):
                    continue
                suffix = os.path.splitext(name)[1].lower()
                if suffix not in TEXT_SUFFIXES and name not in (".env", ".gitignore", ".env.example"):
                    continue
                try:
                    if os.path.getsize(full) > MAX_FILE_BYTES:
                        continue
                    with open(full, "r", encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                except OSError:
                    continue
                self.files.append(SourceFile(rel, text))
        self.all_paths.sort()
        self.files.sort(key=lambda f: f.rel_path)

    @property
    def py_files(self):
        return [f for f in self.files if f.rel_path.endswith(".py")]

    def has_path(self, *names):
        lowered = {p.lower() for p in self.all_paths}
        return any(n.lower() in lowered for n in names)

    def find_file(self, name):
        for f in self.files:
            if f.rel_path.lower() == name.lower():
                return f
        return None

    def search(self, pattern, files=None, skip_tests=False):
        """Yield (file, line_number, line_text) for regex matches."""
        import re

        regex = re.compile(pattern)
        for f in files if files is not None else self.files:
            if skip_tests and f.is_test:
                continue
            for idx, line in enumerate(f.lines, start=1):
                if regex.search(line):
                    yield f, idx, line
