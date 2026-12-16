"""Read-only source inventory for Step 3.9.1 (Python standard library only)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import tokenize
import zipfile

SOURCE_DIRS = ("edge_ai", "scripts", "tests")
SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "venv", "build", "dist", "benchmark_results"}
CONFIG_FILES = ("pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini", ".gitignore")


def inside(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root)


def candidates(root: Path):
    found = set()
    for name in SOURCE_DIRS:
        folder = root / name
        if not folder.is_dir() or folder.is_symlink():
            continue
        for path in folder.rglob("*.py"):
            parts = path.relative_to(root).parts
            if any(p in SKIP_DIRS or p.startswith(".") or p.endswith("-env") for p in parts[:-1]):
                continue
            if path.is_file() and not path.is_symlink() and inside(path, root):
                found.add(path)
    for path in [*(root / n for n in CONFIG_FILES), *root.glob("requirements*.txt")]:
        if path.is_file() and not path.is_symlink() and inside(path, root):
            found.add(path)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def signature(node):
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = " -> " + ast.unparse(node.returns) if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def inspect_python(path: Path):
    with tokenize.open(path) as f:
        source = f.read()
    tree = ast.parse(source, filename=path.name)
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    imports = []
    direct = {id(n) for n in tree.body}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append({"line": node.lineno, "statement": ast.unparse(node), "direct_module_level": id(node) in direct})
    symbols = []
    for node in tree.body:
        if isinstance(node, functions):
            symbols.append({"kind": "function", "name": node.name, "signature": signature(node), "line": node.lineno, "end_line": node.end_lineno})
        elif isinstance(node, ast.ClassDef):
            symbols.append({"kind": "class", "name": node.name, "line": node.lineno, "end_line": node.end_lineno,
                            "bases": [ast.unparse(b) for b in node.bases],
                            "methods": [{"name": m.name, "signature": signature(m), "line": m.lineno, "end_line": m.end_lineno} for m in node.body if isinstance(m, functions)]})
    # Heuristic: directly visible calls in module-level expressions/assignments.
    # Calls hidden in control flow, decorators, or function defaults are not covered.
    module_calls = []
    for node in tree.body:
        if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign)):
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    module_calls.append({"line": call.lineno, "callee": ast.unparse(call.func)})
    return {"lines": len(source.splitlines()), "imports": sorted(imports, key=lambda n: n["line"]),
            "symbols": symbols, "module_call_candidates": module_calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/source_audit"))
    parser.add_argument("--include-source", action="store_true", help="Also archive selected source/config files. Review before sharing.")
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "edge_ai").is_dir():
        parser.error("Expected edge_ai/ in the project root. Run from the repository root or pass --root.")
    out = args.output if args.output.is_absolute() else root / args.output
    out.mkdir(parents=True, exist_ok=True)
    paths = candidates(root)
    records, errors = [], []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        record = {"path": relative}
        try:
            data = path.read_bytes()
            record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            if path.suffix == ".py":
                record.update(inspect_python(path))
        except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
            errors.append({"path": relative, "error": str(exc)})
        records.append(record)
    report = {"schema_version": 1, "status": "issues_found" if errors else "inventory_complete",
              "python": sys.version.split()[0], "roots": list(SOURCE_DIRS),
              "missing_roots": [n for n in SOURCE_DIRS if not (root / n).is_dir()],
              "files": records, "file_count": len(records),
              "python_file_count": sum(r["path"].endswith(".py") for r in records),
              "parse_errors": errors,
              "limitations": ["Static AST inventory; project modules are not imported or executed.",
                              "Module-call candidates are heuristic, not verified side effects.",
                              "No runtime dependency, thread-safety, resource lifetime or duplication proof.",
                              "Only selected source directories and root packaging/config files are included."]}
    (out / "source_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.include_source:
        with zipfile.ZipFile(out / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in paths:
                z.write(path, path.relative_to(root).as_posix())
        print(f"Source snapshot: {out / 'source_snapshot.zip'} (review before sharing)")
    print(f"Status: {report['status']} | Files: {len(records)} | Python: {report['python_file_count']} | Errors: {len(errors)}")
    print(f"Report: {out / 'source_audit.json'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
