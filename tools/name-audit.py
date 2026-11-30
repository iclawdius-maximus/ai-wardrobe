#!/usr/bin/env python3
"""Static NameError audit — catches undefined names WITHOUT executing (v21.2).

Why this exists: local validation cannot execute the real Anny fit (Colab-only,
GPU), so port errors like missing imports or missing params escape every
test that stubs the fit — and surface as failed Colab jobs. This audit walks
every function via AST and flags Name loads with no binding anywhere
(params, stores, imports, module globals, builtins). It would have caught
both v21 failures (missing `import torch`, missing `silhouette_smooth_weight`
param) before shipping.

Usage: venv-python tools/name-audit.py  -> exit 1 if any issues found.
"""
import ast, builtins, sys, os

MODULES = [
    "common.py",
    "m0_reconstruct.py",
    "render_studio.py",
    "photo_appearance.py",
    "photo_texture_bake.py",
    "detail_mesh.py",
    "gbuffer_export.py",
    "photoreal_qa.py",
    "photoreal_still.py",
    "m0_mhr_to_anny.py",
    "m0_measurements.py",
    "m2_drape.py",
    "m3_compose.py",
    "worker.py",
]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Names available without local binding: builtins + module dunders + imported/typing names used in this codebase
SAFE = set(dir(builtins)) | {
    "__file__", "__name__", "__package__", "__doc__",
    "torch", "np", "F", "Optional", "Dict", "List", "Tuple", "Any", "Sequence",
    "Path", "Iterable", "deque", "time", "json", "os", "re", "math",
}

def module_defined(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        names.add(n.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names

def main():
    issues = 0
    for mod in MODULES:
        path = os.path.join(REPO, "spike", mod)
        src = open(path).read()
        tree = ast.parse(src)
        global_names = module_defined(tree) | SAFE

        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            defined = set()
            a = node.args
            for arg in [*a.args, *a.kwonlyargs]:
                defined.add(arg.arg)
            if a.vararg: defined.add(a.vararg.arg)
            if a.kwarg: defined.add(a.kwarg.arg)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    defined.add(sub.id)
                elif isinstance(sub, ast.arg):
                    defined.add(sub.arg)
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defined.add(sub.name)
                elif isinstance(sub, ast.ExceptHandler) and sub.name:
                    defined.add(sub.name)
                elif isinstance(sub, ast.comprehension):
                    for t in ast.walk(sub.target):
                        if isinstance(t, ast.Name):
                            defined.add(t.id)

            loads = {n.id for n in ast.walk(node)
                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            missing = sorted(loads - defined - global_names)
            if missing:
                issues += 1
                print(f"{mod} :: {node.name} (line {node.lineno}) — UNDEFINED: {missing}")
    if issues:
        print(f"AUDIT FAILED — {issues} function(s) with undefined names")
        sys.exit(1)
    print("AUDIT CLEAN — 0 undefined names across all edited modules")

if __name__ == "__main__":
    main()
