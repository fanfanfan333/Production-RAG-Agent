"""路由前缀一致性守卫（防 `/projects/projects` 这类双重前缀复发）。

线上实测：``projects.py`` 里 ``APIRouter(prefix="/projects")`` 与装饰器
``@router.get("/projects")`` 叠加，实际暴露成 ``/projects/projects``，
而模块 docstring 与 OpenAPI 习惯都指向 ``/projects`` —— 任何按文档调用的
客户端都会 404，且从代码上"看起来完全正常"（没有报错、测试不覆盖路径）。

两道守卫：
  1. 静态：全仓 api 模块不得出现「装饰器路径以自身 prefix 开头」；
  2. 契约：projects 的对外路径必须是 `/projects...`，不得出现双前缀。
"""
from __future__ import annotations

import ast
from pathlib import Path

API_DIR = Path(__file__).resolve().parents[1] / "app" / "api"


def _router_prefixes(tree: ast.Module) -> dict[str, str]:
    """收集 `name = APIRouter(prefix="/x")` 形式的变量 → 前缀。"""
    prefixes: dict[str, str] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        func = node.value.func
        name = getattr(func, "id", None) or getattr(func, "attr", None)
        if name != "APIRouter":
            continue
        prefix = None
        for kw in node.value.keywords:
            if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                prefix = kw.value.value
        if not prefix:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                prefixes[target.id] = prefix
    return prefixes


def test_no_router_repeats_its_prefix():
    """任何 api 模块都不该把 prefix 再写进装饰器路径。"""
    offenders: list[str] = []
    for path in sorted(API_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        prefixes = _router_prefixes(tree)
        if not prefixes:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if not isinstance(dec, ast.Call):
                    continue
                func = dec.func
                if not (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                ):
                    continue
                prefix = prefixes.get(func.value.id)
                if not prefix or not dec.args:
                    continue
                arg = dec.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith(prefix):
                        offenders.append(
                            f"{path.name}:{node.name} -> {prefix} + {arg.value!r}"
                        )
    assert offenders == [], "装饰器路径重复了 router prefix:\n" + "\n".join(offenders)


def test_projects_paths_are_canonical():
    """对外契约：/projects 与 /projects/{id} 存在，双前缀不存在。"""
    from app.main import create_app

    paths = set(create_app().openapi()["paths"])
    assert "/projects" in paths
    assert "/projects/{project_id}" in paths
    assert "/projects/{project_id}/members" in paths
    assert "/projects/{project_id}/members/{user_id}" in paths

    doubled = sorted(p for p in paths if p.startswith("/projects/projects"))
    assert doubled == [], f"存在双重前缀路径: {doubled}"
