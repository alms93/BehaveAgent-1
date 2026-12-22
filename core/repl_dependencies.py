"""Optional-dependency detection and installation for python_repl_tool.

Detects when generated analysis code needs a package that is not installed and
surfaces a MISSING_DEPENDENCY_REQUEST so the agent can ask the user before
installing.
"""

import importlib.util
import os
import re
import subprocess
import sys

from core.repl_diagnostics import INTERNAL_REPL_MODULE_NAMES

OPTIONAL_DEPENDENCY_HINTS = [
    {
        "package": "tabulate",
        "call_names": {"to_markdown"},
        "reason": "markdown table formatting",
    },
]


def _detect_optional_dependency_preflight(code: str | None) -> tuple[str | None, str | None]:
    """Detect a genuinely-called optional dependency before running the cell.

    The check is AST-based so the trigger inside a comment, docstring, string
    literal, or try/except fallback does not abort an otherwise runnable cell.
    """
    if not isinstance(code, str) or not code.strip():
        return None, None
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    for hint in OPTIONAL_DEPENDENCY_HINTS:
        if hint["call_names"] & called_attrs and importlib.util.find_spec(hint["package"]) is None:
            return hint["package"], hint.get("reason")
    return None, None


def _is_local_module(module_name: str, local_dirs=None, code: str | None = None) -> bool:
    """True when the module is a file the analysis wrote itself, not a package to install."""
    top = str(module_name or "").split(".", 1)[0]
    if not top:
        return False
    for directory in local_dirs or ():
        if not directory:
            continue
        base = os.path.join(str(directory), top)
        if os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py")):
            return True
    if isinstance(code, str) and code:
        pattern = r"""['"](?:[^'"]*[/\\])?""" + re.escape(top) + r"""(?:\.py|[/\\]__init__\.py)['"]"""
        if re.search(pattern, code):
            return True
    return False


def _extract_missing_dependency_name(
    text: str | None, local_dirs=None, code: str | None = None
) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    patterns = [
        r"Missing optional dependency '([A-Za-z0-9_.-]+)'",
        r"No module named '([A-Za-z0-9_.-]+)'",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            module_name = match.group(1)
            if module_name in INTERNAL_REPL_MODULE_NAMES:
                return None
            if _is_local_module(module_name, local_dirs, code):
                return None
            return module_name
    return None


def install_python_package(package_name: str) -> tuple[bool, str]:
    safe_name = (package_name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", safe_name):
        return False, f"Refusing to install invalid package name: {package_name!r}"
    command = [sys.executable, "-m", "pip", "install", safe_name]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
    except Exception as exc:
        return False, f"Install failed: {type(exc).__name__}: {exc}"
    output = "\n".join(part for part in [completed.stdout.strip(), completed.stderr.strip()] if part).strip()
    if completed.returncode == 0:
        importlib.invalidate_caches()
        return True, output or f"Installed {safe_name}."
    return False, output or f"`pip install {safe_name}` failed with exit code {completed.returncode}."
