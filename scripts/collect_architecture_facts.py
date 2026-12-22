"""Programmatically collect architecture facts from TruthGuard code, live Postgres, OpenAPI, tests, and UI.

Outputs `DOCUMENTS/architecture/facts.json`. Never logs or persists API keys or sensitive secrets.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ingestion.ingest import ingest_file  # noqa: E402
from truthguard.ledger.db import engine, get_database_url  # noqa: E402
from truthguard.ledger.models import Base  # noqa: E402

logger = logging.getLogger(__name__)

_IGNORE_DIRS = {
    ".venv",
    "node_modules",
    ".cache",
    "dist",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "playwright-report",
    "test-results",
}

_SENSITIVE_ENV_VARS = {
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "POSTGRES_PASSWORD",
    "DATABASE_URL",
}

_FILE_PURPOSE_OVERRIDES: dict[str, str] = {
    "truthguard/.env.example": "Environment configuration template listing all backend/LLM/retrieval/critic/resolver variables.",
    "truthguard/alembic.ini": "Alembic migration runner configuration pointing to truthguard/alembic.",
    "truthguard/docker-compose.yml": "Docker Compose specification running pgvector/pgvector:pg16 PostgreSQL container.",
    "truthguard/pytest.ini": "Pytest configuration setting pythonpath and testpaths.",
    "truthguard/README.md": "Project setup, API reference, multi-provider LLM, Critic, Resolver, and architecture rebuild documentation.",
    "truthguard/requirements.txt": "Pinned minimum Python package dependencies for TruthGuard backend.",
    "frontend/package.json": "Frontend React + Vite + TypeScript + Playwright manifest and npm scripts.",
    "frontend/tsconfig.json": "Strict TypeScript compiler configuration (noImplicitAny, noUnusedLocals).",
    "frontend/vite.config.ts": "Vite dev server configuration listening on port 3000.",
    "frontend/src/api.ts": "Typed HTTP client wrapping every TruthGuard FastAPI endpoint with AbortController support.",
    "frontend/src/App.tsx": "Root React router shell, header backend health poll indicator, and 5 navigation views.",
    "frontend/src/main.tsx": "Frontend DOM entrypoint mounting BrowserRouter and App.",
    "frontend/src/styles.css": "Global application stylesheet for TruthGuard UI panels, badges, and responsive layout.",
    "frontend/src/types.ts": "Strict TypeScript interfaces mirroring backend Pydantic API schemas (no any).",
    "frontend/src/components/Badge.tsx": "Reusable status pill badge component (green, amber, blue, red, neutral).",
    "frontend/src/components/CriticReviewPanel.tsx": "Step 4 Red-Team Critic UI panel showing status, 5 deck checks, timeline, findings, and removed claims.",
    "frontend/src/components/EmptyState.tsx": "Reusable empty-state placeholder panel component.",
    "frontend/src/components/ErrorBox.tsx": "Accessible role=alert error banner component.",
    "frontend/src/components/ResolutionPanel.tsx": "Step 5 Authority Calculus UI panel showing resolved winners, rule trail, eliminations, and scope actions.",
    "frontend/src/components/Spinner.tsx": "Accessible status spinner component.",
    "frontend/src/components/Table.tsx": "Generic typed tabular grid component with row selection support.",
    "frontend/src/pages/ClaimsPage.tsx": "Claims explorer page with document/subject filters, quote viewer, and supersession inspector.",
    "frontend/src/pages/ConflictsPage.tsx": "Side-by-side comparison page for superseding and conflicting ledger claims.",
    "frontend/src/pages/DocumentsPage.tsx": "Document inventory page linking to per-document claims.",
    "frontend/src/pages/SearchPage.tsx": "Combined Search + Ask workspace rendering ResolutionPanel, DraftAnswer, CriticReviewPanel, and raw retrieval hits.",
    "frontend/src/pages/UploadPage.tsx": "Drag-and-drop document upload form triggering POST /ingest and displaying IngestReport.",
}


def _first_doc_line(doc: Optional[str]) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _collect_meta() -> dict[str, Any]:
    git_hash = "unknown"
    git_date = "unknown"
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True
        ).strip()
        git_date = subprocess.check_output(
            ["git", "show", "-s", "--format=%ci", "HEAD"], cwd=str(_REPO_ROOT), text=True
        ).strip()
    except Exception as exc:
        logger.warning("Could not read git metadata: %s", exc)

    pptx_files = [
        str(p.relative_to(_REPO_ROOT)).replace("\\", "/")
        for p in _REPO_ROOT.rglob("*.pptx")
        if not any(part in _IGNORE_DIRS for part in p.parts)
    ]
    return {
        "git_commit": git_hash,
        "git_commit_date": git_date,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_at_local": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "python_version": sys.version.split()[0],
        "pptx_deck_present": bool(pptx_files),
        "pptx_files": pptx_files,
        "repo_root_name": _REPO_ROOT.name,
    }


def _collect_repo_layout() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(_REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORE_DIRS)
        rel_root = Path(root).relative_to(_REPO_ROOT)
        for fname in sorted(files):
            if fname == ".env":
                entries.append(
                    {
                        "path": str(rel_root / fname).replace("\\", "/").lstrip("./"),
                        "category": "config_secret_excluded",
                        "purpose": "Local runtime environment overrides (values excluded from architecture docs).",
                        "loc": None,
                    }
                )
                continue
            fpath = Path(root) / fname
            rel_path = str(fpath.relative_to(_REPO_ROOT)).replace("\\", "/")
            if rel_path.startswith("DOCUMENTS/architecture/") or rel_path.startswith("docs/architecture/"):
                continue
            purpose = _FILE_PURPOSE_OVERRIDES.get(rel_path, "")
            loc: Optional[int] = None
            if fpath.suffix == ".py":
                try:
                    src = fpath.read_text(encoding="utf-8")
                    loc = len(src.splitlines())
                    tree = ast.parse(src)
                    doc = ast.get_docstring(tree)
                    if doc:
                        purpose = _first_doc_line(doc)
                except Exception:
                    pass
            elif fpath.suffix in {".ts", ".tsx", ".css", ".json", ".yml", ".yaml", ".ini", ".txt"}:
                try:
                    loc = len(fpath.read_text(encoding="utf-8").splitlines())
                except Exception:
                    pass
            elif fpath.suffix == ".meta.json":
                purpose = f"Fixture metadata sidecar for {fname.replace('.meta.json', '')}."
            if not purpose and "tests/fixtures/" in rel_path:
                purpose = "Offline policy fixture text for ingestion, supersession, and retrieval tests."
            if not purpose and "alembic/versions/" in rel_path:
                purpose = "Database schema migration script."
            entries.append(
                {
                    "path": rel_path,
                    "category": fpath.suffix.lstrip(".") or "other",
                    "purpose": purpose,
                    "loc": loc,
                }
            )
    return entries


def _collect_technology_stack() -> dict[str, Any]:
    reqs_path = _REPO_ROOT / "truthguard" / "requirements.txt"
    python_deps: list[dict[str, str]] = []
    if reqs_path.exists():
        for raw in reqs_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([A-Za-z0-9_\-\[\]]+)\s*(.*)$", line)
            if m:
                python_deps.append({"package": m.group(1), "spec": m.group(2).strip()})

    pkg_path = _REPO_ROOT / "frontend" / "package.json"
    fe_deps: list[dict[str, str]] = []
    fe_dev_deps: list[dict[str, str]] = []
    if pkg_path.exists():
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
        for k, v in sorted((pkg.get("dependencies") or {}).items()):
            fe_deps.append({"package": k, "spec": str(v)})
        for k, v in sorted((pkg.get("devDependencies") or {}).items()):
            fe_dev_deps.append({"package": k, "spec": str(v)})

    compose_path = _REPO_ROOT / "truthguard" / "docker-compose.yml"
    docker_text = compose_path.read_text(encoding="utf-8") if compose_path.exists() else ""
    images = re.findall(r"image:\s*(\S+)", docker_text)

    return {
        "python_packages": python_deps,
        "frontend_dependencies": fe_deps,
        "frontend_dev_dependencies": fe_dev_deps,
        "docker_images": images,
        "docker_compose_raw": docker_text.strip(),
    }


def _resolve_module_name(rel_path: str) -> str:
    no_ext = rel_path[:-3]
    parts = no_ext.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _format_arg_sig(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [a.arg for a in fn_node.args.posonlyargs]
    args.extend(a.arg for a in fn_node.args.args)
    if fn_node.args.vararg:
        args.append(f"*{fn_node.args.vararg.arg}")
    if fn_node.args.kwonlyargs:
        if not fn_node.args.vararg:
            args.append("*")
        args.extend(a.arg for a in fn_node.args.kwonlyargs)
    if fn_node.args.kwarg:
        args.append(f"**{fn_node.args.kwarg.arg}")
    return f"({', '.join(args)})"


def _collect_ast_modules_and_constants() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    truthguard_dir = _REPO_ROOT / "truthguard"
    modules: dict[str, Any] = {}
    all_module_names: set[str] = set()

    py_files = sorted(
        p
        for p in truthguard_dir.rglob("*.py")
        if "__pycache__" not in p.parts
        and "tests" not in p.relative_to(truthguard_dir).parts
        and "alembic" not in p.relative_to(truthguard_dir).parts
    )
    for pf in py_files:
        rel = str(pf.relative_to(_REPO_ROOT)).replace("\\", "/")
        all_module_names.add(_resolve_module_name(rel))

    edges_map: dict[tuple[str, str], set[str]] = {}
    constants_out: list[dict[str, Any]] = []
    env_usages: list[dict[str, Any]] = []

    for pf in py_files:
        rel = str(pf.relative_to(_REPO_ROOT)).replace("\\", "/")
        mod_name = _resolve_module_name(rel)
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        loc = len(src.splitlines())
        doc = _first_doc_line(ast.get_docstring(tree))

        classes_info: list[dict[str, Any]] = []
        funcs_info: list[dict[str, Any]] = []
        ext_imports: set[str] = set()

        # Import scan + env var scan across entire AST
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    if target.startswith("truthguard"):
                        edges_map.setdefault((mod_name, target), set()).add("*")
                    else:
                        ext_imports.add(target.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("truthguard"):
                    target = node.module
                    names = {a.name for a in node.names}
                    if target not in all_module_names:
                        # Handle "from truthguard.pkg import submod"
                        for a in node.names:
                            cand = f"{target}.{a.name}"
                            if cand in all_module_names:
                                edges_map.setdefault((mod_name, cand), set()).add(a.name)
                            else:
                                edges_map.setdefault((mod_name, target), set()).add(a.name)
                    else:
                        edges_map.setdefault((mod_name, target), set()).update(names)
                elif node.module:
                    ext_imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                # Detect os.getenv("VAR", default) / os.environ.get("VAR", default)
                is_getenv = (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"getenv", "get"}
                    and (
                        (isinstance(node.func.value, ast.Name) and node.func.value.id == "os")
                        or (
                            isinstance(node.func.value, ast.Attribute)
                            and node.func.value.attr == "environ"
                        )
                    )
                )
                if is_getenv and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    var_name = node.args[0].value
                    default_repr = None
                    if len(node.args) >= 2:
                        default_repr = ast.unparse(node.args[1])
                    else:
                        for kw in node.keywords:
                            if kw.arg == "default":
                                default_repr = ast.unparse(kw.value)
                    env_usages.append(
                        {
                            "var": var_name,
                            "code_default_expr": default_repr,
                            "file": rel,
                            "line": node.lineno,
                        }
                    )

        # Top-level definitions + constants
        imported_mod = None
        try:
            imported_mod = importlib.import_module(mod_name)
        except Exception as exc:
            logger.warning("Could not import module %s for runtime inspection: %s", mod_name, exc)

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                methods = [
                    m.name for m in stmt.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                classes_info.append(
                    {
                        "name": stmt.name,
                        "line": stmt.lineno,
                        "bases": [ast.unparse(b) for b in stmt.bases],
                        "docstring": _first_doc_line(ast.get_docstring(stmt)),
                        "methods": methods,
                    }
                )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs_info.append(
                    {
                        "name": stmt.name,
                        "line": stmt.lineno,
                        "is_async": isinstance(stmt, ast.AsyncFunctionDef),
                        "signature": f"{stmt.name}{_format_arg_sig(stmt)}",
                        "docstring": _first_doc_line(ast.get_docstring(stmt)),
                    }
                )
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Name) and re.match(r"^_?[A-Z][A-Z0-9_]*$", tgt.id):
                        cname = tgt.id
                        if cname in {"UUID", "TSVECTOR", "JSONB", "Base"}:
                            continue
                        raw_src = ast.unparse(stmt.value) if stmt.value is not None else ""
                        val_type = "unknown"
                        val_serialized: Any = raw_src
                        if imported_mod is not None and hasattr(imported_mod, cname):
                            obj = getattr(imported_mod, cname)
                            if isinstance(obj, re.Pattern):
                                val_type = "re.Pattern"
                                val_serialized = {
                                    "pattern": obj.pattern,
                                    "flags": str(obj.flags),
                                }
                            elif isinstance(obj, (int, float, bool, str)):
                                val_type = type(obj).__name__
                                val_serialized = obj
                            elif isinstance(obj, (tuple, list, set, frozenset)):
                                val_type = type(obj).__name__
                                items = list(obj)
                                if items and isinstance(items[0], tuple) and len(items[0]) == 2 and isinstance(items[0][1], re.Pattern):
                                    val_serialized = [
                                        {"name": k, "pattern": p.pattern} for k, p in items
                                    ]
                                else:
                                    val_serialized = [str(x) if not isinstance(x, (int, float, bool, str)) else x for x in sorted(items, key=str)] if isinstance(obj, (set, frozenset)) else [
                                        x if isinstance(x, (int, float, bool, str, list, dict)) else str(x) for x in items
                                    ]
                            elif isinstance(obj, dict):
                                val_type = "dict"
                                val_serialized = {
                                    str(k): (v if isinstance(v, (int, float, bool, str, list, dict, type(None))) else str(v))
                                    for k, v in obj.items()
                                }
                        constants_out.append(
                            {
                                "module": mod_name,
                                "file": rel,
                                "line": stmt.lineno,
                                "name": cname,
                                "type": val_type,
                                "value": val_serialized,
                            }
                        )

        parts = mod_name.split(".")
        pkg = parts[1] if len(parts) > 2 else "root"
        modules[mod_name] = {
            "path": rel,
            "package": pkg,
            "loc": loc,
            "docstring": doc,
            "classes": classes_info,
            "functions": funcs_info,
            "external_imports": sorted(ext_imports),
        }

    edges = [
        {"from": src_m, "to": dst_m, "symbols": sorted(syms)}
        for (src_m, dst_m), syms in sorted(edges_map.items())
        if src_m != dst_m
    ]
    return modules, edges, constants_out, env_usages


def _collect_env_table(env_usages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    env_example_path = _REPO_ROOT / "truthguard" / ".env.example"
    example_vals: dict[str, str] = {}
    if env_example_path.exists():
        for raw in env_example_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            example_vals[k.strip()] = v.strip()

    grouped: dict[str, dict[str, Any]] = {}
    for k, v in example_vals.items():
        masked = "<secret>" if k in _SENSITIVE_ENV_VARS and v and "your-" not in v else v
        grouped[k] = {
            "variable": k,
            "env_example_default": masked,
            "code_defaults": [],
            "used_in": [],
        }

    for u in env_usages:
        var = u["var"]
        entry = grouped.setdefault(
            var,
            {
                "variable": var,
                "env_example_default": None,
                "code_defaults": [],
                "used_in": [],
            },
        )
        if u["code_default_expr"] and u["code_default_expr"] not in entry["code_defaults"]:
            entry["code_defaults"].append(u["code_default_expr"])
        loc = f"{u['file']}:{u['line']}"
        if loc not in entry["used_in"]:
            entry["used_in"].append(loc)

    return [grouped[k] for k in sorted(grouped.keys())]


def _collect_database_schema() -> dict[str, Any]:
    with engine.connect() as conn:
        pg_version = conn.execute(text("SELECT version()")).scalar()
        extensions = [
            {"extname": str(r[0]), "extversion": str(r[1])}
            for r in conn.execute(
                text("SELECT extname, extversion FROM pg_extension ORDER BY extname")
            ).all()
        ]
        alembic_ver = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
        table_names = [
            str(r[0])
            for r in conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                    "ORDER BY table_name"
                )
            ).all()
        ]

        tables: list[dict[str, Any]] = []
        for tname in table_names:
            row_count = int(conn.execute(text(f'SELECT COUNT(*) FROM "{tname}"')).scalar() or 0)
            cols = [
                {
                    "name": str(r[0]),
                    "data_type": str(r[1]),
                    "udt_name": str(r[2]),
                    "max_length": int(r[3]) if r[3] is not None else None,
                    "nullable": str(r[4]) == "YES",
                    "default": str(r[5]) if r[5] is not None else None,
                    "is_generated": str(r[6]),
                    "generation_expression": str(r[7]) if r[7] is not None else None,
                }
                for r in conn.execute(
                    text(
                        """
                        SELECT column_name, data_type, udt_name, character_maximum_length,
                               is_nullable, column_default, is_generated, generation_expression
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = :t
                        ORDER BY ordinal_position
                        """
                    ),
                    {"t": tname},
                ).all()
            ]
            pk_cols = [
                str(r[0])
                for r in conn.execute(
                    text(
                        """
                        SELECT kcu.column_name
                        FROM information_schema.table_constraints tc
                        JOIN information_schema.key_column_usage kcu
                          ON tc.constraint_name = kcu.constraint_name
                         AND tc.table_schema = kcu.table_schema
                        WHERE tc.table_schema = 'public'
                          AND tc.table_name = :t
                          AND tc.constraint_type = 'PRIMARY KEY'
                        ORDER BY kcu.ordinal_position
                        """
                    ),
                    {"t": tname},
                ).all()
            ]
            fks = [
                {
                    "constraint_name": str(r[0]),
                    "column": str(r[1]),
                    "ref_table": str(r[2]),
                    "ref_column": str(r[3]),
                    "on_delete": str(r[4]),
                }
                for r in conn.execute(
                    text(
                        """
                        SELECT tc.constraint_name, kcu.column_name,
                               ccu.table_name AS foreign_table_name,
                               ccu.column_name AS foreign_column_name,
                               rc.delete_rule
                        FROM information_schema.table_constraints tc
                        JOIN information_schema.key_column_usage kcu
                          ON tc.constraint_name = kcu.constraint_name
                         AND tc.table_schema = kcu.table_schema
                        JOIN information_schema.constraint_column_usage ccu
                          ON ccu.constraint_name = tc.constraint_name
                         AND ccu.table_schema = tc.table_schema
                        JOIN information_schema.referential_constraints rc
                          ON rc.constraint_name = tc.constraint_name
                         AND rc.constraint_schema = tc.table_schema
                        WHERE tc.table_schema = 'public'
                          AND tc.table_name = :t
                          AND tc.constraint_type = 'FOREIGN KEY'
                        ORDER BY tc.constraint_name, kcu.column_name
                        """
                    ),
                    {"t": tname},
                ).all()
            ]
            uniques = [
                {"constraint_name": str(r[0]), "column": str(r[1])}
                for r in conn.execute(
                    text(
                        """
                        SELECT tc.constraint_name, kcu.column_name
                        FROM information_schema.table_constraints tc
                        JOIN information_schema.key_column_usage kcu
                          ON tc.constraint_name = kcu.constraint_name
                         AND tc.table_schema = kcu.table_schema
                        WHERE tc.table_schema = 'public'
                          AND tc.table_name = :t
                          AND tc.constraint_type = 'UNIQUE'
                        ORDER BY tc.constraint_name, kcu.ordinal_position
                        """
                    ),
                    {"t": tname},
                ).all()
            ]
            indexes = [
                {
                    "name": str(r[0]),
                    "definition": str(r[1]),
                    "using": (
                        re.search(r"USING\s+(\w+)", str(r[1]), re.IGNORECASE).group(1).lower()
                        if re.search(r"USING\s+(\w+)", str(r[1]), re.IGNORECASE)
                        else "btree"
                    ),
                }
                for r in conn.execute(
                    text(
                        """
                        SELECT indexname, indexdef
                        FROM pg_indexes
                        WHERE schemaname = 'public' AND tablename = :t
                        ORDER BY indexname
                        """
                    ),
                    {"t": tname},
                ).all()
            ]
            tables.append(
                {
                    "name": tname,
                    "row_count": row_count,
                    "primary_key": pk_cols,
                    "columns": cols,
                    "foreign_keys": fks,
                    "unique_constraints": uniques,
                    "indexes": indexes,
                }
            )

        live_docs = [
            {
                "doc_id": str(r[0]),
                "title": str(r[1]),
                "doc_type": str(r[2]) if r[2] else None,
                "issuer": str(r[3]) if r[3] else None,
                "issue_date": r[4].isoformat() if r[4] else None,
                "effective_date": r[5].isoformat() if r[5] else None,
                "version": str(r[6]) if r[6] else None,
                "claim_count": int(r[7]),
                "chunk_count": int(r[8]),
            }
            for r in conn.execute(
                text(
                    """
                    SELECT d.doc_id, d.title, d.doc_type, d.issuer, d.issue_date, d.effective_date, d.version,
                           COALESCE((SELECT COUNT(*) FROM claims c WHERE c.doc_id = d.doc_id), 0) AS claim_count,
                           COALESCE((SELECT COUNT(*) FROM chunks ch WHERE ch.doc_id = d.doc_id), 0) AS chunk_count
                    FROM documents d
                    ORDER BY d.created_at
                    """
                )
            ).all()
        ]
        distinct_scopes = [
            {"scope": str(r[0]), "count": int(r[1])}
            for r in conn.execute(
                text(
                    "SELECT scope, COUNT(*) FROM claims WHERE scope IS NOT NULL "
                    "GROUP BY scope ORDER BY COUNT(*) DESC, scope ASC"
                )
            ).all()
        ]
        distinct_keys_count = int(
            conn.execute(
                text("SELECT COUNT(*) FROM (SELECT DISTINCT subject, predicate FROM claims) s")
            ).scalar()
            or 0
        )

    migrations: list[dict[str, Any]] = []
    mig_dir = _REPO_ROOT / "truthguard" / "alembic" / "versions"
    for mf in sorted(mig_dir.glob("*.py")):
        if mf.name == "__init__.py":
            continue
        src = mf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        doc = _first_doc_line(ast.get_docstring(tree))
        rev_m = re.search(r'revision(?:\s*:\s*str)?\s*=\s*"([^"]+)"', src)
        down_m = re.search(r'down_revision[^=]*=\s*(?:"([^"]+)"|None)', src)
        date_m = re.search(r"Create Date:\s*([^\n]+)", src)
        migrations.append(
            {
                "file": str(mf.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "revision": rev_m.group(1) if rev_m else mf.stem,
                "down_revision": down_m.group(1) if down_m else None,
                "create_date": date_m.group(1).strip() if date_m else "",
                "summary": doc,
            }
        )

    return {
        "postgres_version": pg_version,
        "extensions": extensions,
        "alembic_version": str(alembic_ver) if alembic_ver else None,
        "migrations": migrations,
        "tables": tables,
        "live_documents": live_docs,
        "distinct_ledger_keys_count": distinct_keys_count,
        "distinct_scopes": distinct_scopes,
    }


def _collect_openapi(api_url: str) -> dict[str, Any]:
    raw_spec: dict[str, Any]
    source_label = f"{api_url}/openapi.json"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(source_label)
        resp.raise_for_status()
        raw_spec = resp.json()

    schemas = (raw_spec.get("components") or {}).get("schemas") or {}

    def _ref_name(schema_obj: Any) -> Optional[str]:
        if not isinstance(schema_obj, dict):
            return None
        if "$ref" in schema_obj:
            return str(schema_obj["$ref"]).split("/")[-1]
        if schema_obj.get("type") == "array" and isinstance(schema_obj.get("items"), dict):
            inner = _ref_name(schema_obj["items"])
            return f"list[{inner}]" if inner else "list"
        return schema_obj.get("title") or schema_obj.get("type")

    endpoints: list[dict[str, Any]] = []
    for path, methods_dict in raw_spec.get("paths", {}).items():
        if not isinstance(methods_dict, dict):
            continue
        for method, op in methods_dict.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            params = [
                {
                    "name": p.get("name"),
                    "in": p.get("in"),
                    "required": bool(p.get("required")),
                    "schema": _ref_name(p.get("schema")),
                }
                for p in (op.get("parameters") or [])
            ]
            req_body = op.get("requestBody") or {}
            req_content = req_body.get("content") or {}
            req_media = next(iter(req_content.keys()), None)
            req_model = (
                _ref_name((req_content.get(req_media) or {}).get("schema"))
                if req_media
                else None
            )
            responses = op.get("responses") or {}
            res_200 = responses.get("200") or {}
            res_content = res_200.get("content") or {}
            res_media = next(iter(res_content.keys()), None)
            res_model = (
                _ref_name((res_content.get(res_media) or {}).get("schema"))
                if res_media
                else None
            )
            endpoints.append(
                {
                    "method": method.upper(),
                    "path": path,
                    "operation_id": op.get("operationId"),
                    "summary": op.get("summary") or "",
                    "parameters": params,
                    "request_media_type": req_media,
                    "request_model": req_model,
                    "response_model": res_model,
                    "status_codes": sorted(responses.keys()),
                }
            )

    return {
        "source": source_label,
        "title": (raw_spec.get("info") or {}).get("title"),
        "version": (raw_spec.get("info") or {}).get("version"),
        "endpoints": endpoints,
        "component_schema_names": sorted(schemas.keys()),
    }


def _collect_pydantic_schemas() -> list[dict[str, Any]]:
    target_modules = [
        "truthguard.llm_provider",
        "truthguard.ingestion.proposer",
        "truthguard.ingestion.ingest",
        "truthguard.retrieval.query_analysis",
        "truthguard.retrieval.retriever",
        "truthguard.synthesis.schemas",
        "truthguard.critic.schemas",
        "truthguard.critic.config",
        "truthguard.resolver.schemas",
        "truthguard.api.main",
    ]
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for mod_name in target_modules:
        mod = importlib.import_module(mod_name)
        for cls_name, cls_obj in inspect.getmembers(mod, inspect.isclass):
            if cls_obj.__module__ != mod_name:
                continue
            if not issubclass(cls_obj, BaseModel):
                continue
            key = (mod_name, cls_name)
            if key in seen:
                continue
            seen.add(key)
            fields: list[dict[str, Any]] = []
            for fname, finfo in cls_obj.model_fields.items():
                ann = finfo.annotation
                ann_str = getattr(ann, "__name__", None) or str(ann).replace("typing.", "")
                req = finfo.is_required()
                default_val = None
                if not req:
                    if finfo.default_factory is not None:
                        default_val = f"<factory:{getattr(finfo.default_factory, '__name__', 'fn')}>"
                    else:
                        default_val = repr(finfo.default)
                fields.append(
                    {
                        "name": fname,
                        "type": ann_str,
                        "required": req,
                        "default": default_val,
                    }
                )
            out.append(
                {
                    "module": mod_name,
                    "name": cls_name,
                    "docstring": _first_doc_line(cls_obj.__doc__),
                    "fields": fields,
                }
            )
    return out


def _collect_frontend_inventory() -> dict[str, Any]:
    fe_src = _REPO_ROOT / "frontend" / "src"
    app_txt = (fe_src / "App.tsx").read_text(encoding="utf-8")
    routes = [
        {"path": m.group(1), "component": m.group(2)}
        for m in re.finditer(r'<Route\s+path="([^"]+)"\s+element=\{<(\w+)\s*/>\}', app_txt)
    ]

    pages = [
        {
            "name": p.stem,
            "path": str(p.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "loc": len(p.read_text(encoding="utf-8").splitlines()),
        }
        for p in sorted((fe_src / "pages").glob("*.tsx"))
    ]
    components = [
        {
            "name": c.stem,
            "path": str(c.relative_to(_REPO_ROOT)).replace("\\", "/"),
            "loc": len(c.read_text(encoding="utf-8").splitlines()),
        }
        for c in sorted((fe_src / "components").glob("*.tsx"))
    ]

    api_txt = (fe_src / "api.ts").read_text(encoding="utf-8")
    api_calls: list[dict[str, Any]] = []
    fn_blocks = re.finditer(
        r"export function (\w+)\([^)]*\):\s*Promise<([^>]+)>\s*\{(.*?)\n\}",
        api_txt,
        re.DOTALL,
    )
    for m in fn_blocks:
        fn_name, ret_type, body = m.group(1), m.group(2), m.group(3)
        ep_m = re.search(r"requestJson<[^>]+>\(\s*([`\"'])(.*?)\1", body, re.DOTALL)
        method_m = re.search(r'method:\s*"(\w+)"', body)
        raw_ep = ep_m.group(2).strip() if ep_m else ""
        api_calls.append(
            {
                "function": fn_name,
                "method": method_m.group(1) if method_m else "GET",
                "endpoint_expr": raw_ep,
                "return_type": ret_type.strip(),
            }
        )

    types_txt = (fe_src / "types.ts").read_text(encoding="utf-8")
    exported_types = re.findall(r"export (?:interface|type) (\w+)", types_txt)

    return {
        "routes": routes,
        "pages": pages,
        "components": components,
        "api_calls": api_calls,
        "exported_types_count": len(exported_types),
        "exported_types": exported_types,
    }


def _collect_tests(run_pytest: bool = True) -> dict[str, Any]:
    tests_dir = _REPO_ROOT / "truthguard" / "tests"
    inventory: list[dict[str, Any]] = []
    for tf in sorted(tests_dir.glob("test_*.py")):
        src = tf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        test_fns = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]
        inventory.append(
            {
                "file": f"truthguard/tests/{tf.name}",
                "short_name": f"tests/{tf.name}",
                "loc": len(src.splitlines()),
                "docstring": _first_doc_line(ast.get_docstring(tree)),
                "ast_test_count": len(test_fns),
                "test_names": test_fns,
            }
        )

    if not run_pytest:
        return {
            "executed": False,
            "inventory": inventory,
            "per_file_results": {},
            "summary_line": "pytest execution skipped by flag",
            "passed": 0,
            "failed": 0,
            "skipped": 0,
        }

    truthguard_dir = _REPO_ROOT / "truthguard"
    pytest_exe = Path(sys.executable).with_name("pytest.exe")
    cmd = (
        [str(pytest_exe), "-v", "--tb=short"]
        if pytest_exe.exists()
        else [sys.executable, "-m", "pytest", "-v", "--tb=short"]
    )
    logger.info("Running %s in %s ...", " ".join(cmd), truthguard_dir)
    proc = subprocess.run(
        cmd,
        cwd=str(truthguard_dir),
        capture_output=True,
        text=True,
    )
    stdout_lines = proc.stdout.splitlines()
    per_file: dict[str, dict[str, int]] = {}
    for line in stdout_lines:
        m = re.match(r"^(tests/test_[^:\s]+\.py)::([^\s]+)\s+(PASSED|FAILED|SKIPPED|ERROR)\b", line)
        if m:
            fpath, _, outcome = m.group(1), m.group(2), m.group(3)
            bucket = per_file.setdefault(fpath, {"passed": 0, "failed": 0, "skipped": 0, "error": 0, "total": 0})
            bucket[outcome.lower()] = bucket.get(outcome.lower(), 0) + 1
            bucket["total"] += 1

    summary_line = ""
    for line in reversed(stdout_lines):
        if "passed" in line or "failed" in line or "error" in line:
            cleaned = line.strip("= ").strip()
            if cleaned:
                summary_line = cleaned
                break

    passed_total = sum(v["passed"] for v in per_file.values())
    failed_total = sum(v["failed"] for v in per_file.values())
    skipped_total = sum(v["skipped"] for v in per_file.values())

    return {
        "executed": True,
        "exit_code": proc.returncode,
        "summary_line": summary_line,
        "passed": passed_total,
        "failed": failed_total,
        "skipped": skipped_total,
        "total_collected": sum(v["total"] for v in per_file.values()),
        "per_file_results": per_file,
        "inventory": inventory,
    }


def _run_isolated_ingest_sample() -> dict[str, Any]:
    """Generate a genuine IngestReport in an isolated temporary Postgres database (FakeLLM)."""
    from truthguard.tests.test_ingest_e2e import FIXTURES_DIR, FakeLLM

    base_url = make_url(get_database_url())
    tmp_db = f"truthguard_arch_sample_{uuid.uuid4().hex[:8]}"
    admin_engine = create_engine(base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{tmp_db}"'))
    admin_engine.dispose()

    tmp_url = base_url.set(database=tmp_db).render_as_string(hide_password=False)
    tmp_engine = create_engine(tmp_url, pool_pre_ping=True)
    try:
        with tmp_engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(tmp_engine)
        with Session(tmp_engine) as session:
            llm = FakeLLM()
            f22 = FIXTURES_DIR / "attendance_2022.txt"
            m22 = json.loads(Path(f"{f22}.meta.json").read_text(encoding="utf-8"))
            ingest_file(f22, meta=m22, session=session, llm_client=llm, use_cache=False)

            f24 = FIXTURES_DIR / "attendance_2024.txt"
            m24 = json.loads(Path(f"{f24}.meta.json").read_text(encoding="utf-8"))
            rep24 = ingest_file(f24, meta=m24, session=session, llm_client=llm, use_cache=False)
            return {
                "sample_mode": "FakeLLM_isolated_temp_db",
                "sample_note": "Produced via FakeLLM on fixture attendance_2024.txt (with attendance_2022.txt) inside an ephemeral isolated Postgres DB.",
                "payload": rep24.model_dump(mode="json"),
            }
    finally:
        tmp_engine.dispose()
        admin_engine = create_engine(base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": tmp_db},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db}"'))
        admin_engine.dispose()


def _collect_samples(api_url: str) -> dict[str, Any]:
    import time as _time

    ingest_sample = _run_isolated_ingest_sample()
    question = "How many days of annual leave does a full-time employee get?"

    with httpx.Client(timeout=120.0) as client:
        t_ret0 = _time.perf_counter()
        ret_resp = client.post(
            f"{api_url}/retrieve",
            json={"question": question, "top_k": 5},
        )
        t_ret_ms = round((_time.perf_counter() - t_ret0) * 1000.0, 2)
        ret_resp.raise_for_status()
        retrieval_live = ret_resp.json()

        ask_live: Optional[dict[str, Any]] = None
        ask_error: Optional[str] = None
        t_ask_ms: Optional[float] = None
        try:
            t_ask0 = _time.perf_counter()
            ask_resp = client.post(
                f"{api_url}/ask",
                json={"question": question, "top_k": 5},
            )
            t_ask_ms = round((_time.perf_counter() - t_ask0) * 1000.0, 2)
            if ask_resp.status_code == 200:
                ask_live = ask_resp.json()
            else:
                ask_error = f"HTTP {ask_resp.status_code}: {ask_resp.text[:300]}"
        except Exception as exc:
            ask_error = str(exc)

    # Extract sub-artifacts directly from /ask response if available
    draft_sample = None
    critic_report_sample = None
    checked_sample = None
    resolved_sample = None
    sample_mode = "unavailable"
    sample_note = ""

    if ask_live is not None:
        llm_info = ask_live.get("llm_info") or {}
        sample_mode = (
            f"live_api ({llm_info.get('provider', 'unknown')}/{llm_info.get('model', 'unknown')}, "
            f"fallback_used={llm_info.get('fallback_used')})"
        )
        sample_note = "Captured live from POST http://localhost:8000/ask against current Postgres documents."
        rounds = ask_live.get("rounds") or []
        if rounds:
            draft_sample = rounds[-1].get("draft")
            critic_report_sample = rounds[-1].get("report")
        resolved_sample = ask_live.get("resolution")
        checked_sample = {k: v for k, v in ask_live.items() if k not in {"resolution", "resolver_warning"}}
    else:
        sample_note = f"Live POST /ask could not complete ({ask_error})."

    return {
        "question": question,
        "ingest_report": ingest_sample,
        "retrieval_result": {
            "sample_mode": "live_api_postgres",
            "wall_ms": t_ret_ms,
            "payload": retrieval_live,
        },
        "ask_pipeline": {
            "sample_mode": sample_mode,
            "sample_note": sample_note,
            "ask_wall_ms": t_ask_ms,
            "error": ask_error,
            "draft_answer": draft_sample,
            "critic_report": critic_report_sample,
            "checked_answer": checked_sample,
            "resolved_answer": resolved_sample,
        },
    }


def _collect_code_excerpts() -> dict[str, Any]:
    """Extract verbatim simplified SQL/ORM functions and confidence constants directly from source."""
    import truthguard.critic.loop as loop_mod
    import truthguard.ingestion.supersession as sup_mod
    import truthguard.retrieval.retriever as ret_mod
    import truthguard.retrieval.search as search_mod

    def _fn_src(fn: Any) -> str:
        try:
            return inspect.getsource(fn).strip()
        except Exception as exc:
            return f"<unavailable: {exc}>"

    return {
        "search_hybrid_search": _fn_src(search_mod.hybrid_search),
        "search_keyword_query_string": _fn_src(search_mod._keyword_query_string),
        "search_apply_claim_filters": _fn_src(search_mod._apply_claim_filters),
        "retriever_retrieve_with_session": _fn_src(ret_mod._retrieve_with_session),
        "supersession_explicit": _fn_src(sup_mod.explicit_links),
        "supersession_implicit": _fn_src(sup_mod.implicit_candidates),
        "supersession_keys_compatible": _fn_src(sup_mod._keys_compatible),
        "critic_loop_run": _fn_src(loop_mod._run_with_session),
    }


def _collect_calibration_metrics() -> dict[str, Any]:
    """Run deterministic offline calibration evaluations for KEY_MERGE_MIN and Critic NLI thresholds."""
    from scripts.calibrate_key_merge import SHOULD_MERGE_PAIRS, SHOULD_NOT_MERGE_PAIRS
    from truthguard.retrieval.query_analysis import get_key_merge_min, key_merge_similarity

    k_min = get_key_merge_min()
    should_scores = [
        key_merge_similarity((s1, a1), (s2, a2), unit1=u1, unit2=u2)[0]
        for (s1, a1, u1), (s2, a2, u2), _ in SHOULD_MERGE_PAIRS
    ]
    should_not_scores = [
        key_merge_similarity((s1, a1), (s2, a2), unit1=u1, unit2=u2)[0]
        for (s1, a1, u1), (s2, a2, u2), _ in SHOULD_NOT_MERGE_PAIRS
    ]
    min_should = min(should_scores) if should_scores else 0.0
    max_should_not = max(should_not_scores) if should_not_scores else 0.0

    # Run offline NLI threshold evaluation using Critic's local CPU NLI model (cached)
    nli_summary: dict[str, Any] = {}
    try:
        from scripts.calibrate_critic import CALIBRATION_CASES
        from truthguard.critic.checks.nli_check import score_nli_pairs
        from truthguard.critic.config import DEFAULT_NLI_CACHE_DIR, get_critic_settings

        cfg = get_critic_settings()
        pairs = [(prem, stmt) for (stmt, prem, _, _) in CALIBRATION_CASES]
        scores_list, cache_hits = score_nli_pairs(
            pairs,
            model_name=cfg.nli_model,
            cache_dir=DEFAULT_NLI_CACHE_DIR,
        )

        def _eval(ent_min: float, con_min: float) -> dict[str, Any]:
            tp = fp = fn = tn = border = 0
            for (_, _, _, true_lbl), sc in zip(CALIBRATION_CASES, scores_list):
                if sc["entailment"] >= ent_min:
                    band = "SUPPORTED"
                elif sc["contradiction"] >= con_min:
                    band = "CONTRADICTED"
                else:
                    band = "BORDERLINE"
                    border += 1
                pred_unsupp = band != "SUPPORTED"
                true_unsupp = true_lbl != "SUPPORTED"
                if pred_unsupp and true_unsupp:
                    tp += 1
                elif pred_unsupp and not true_unsupp:
                    fp += 1
                elif not pred_unsupp and true_unsupp:
                    fn += 1
                else:
                    tn += 1
            prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
            rec = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
            b_share = round(border / len(CALIBRATION_CASES), 4)
            return {
                "entail_min": ent_min,
                "contra_min": con_min,
                "precision": prec,
                "recall": rec,
                "borderline_count": border,
                "borderline_share": b_share,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }

        nli_summary = {
            "total_pairs": len(CALIBRATION_CASES),
            "nli_model": cfg.nli_model,
            "cache_hits": cache_hits,
            "configured_defaults_eval": _eval(cfg.nli_entail_min, cfg.nli_contra_min),
            "best_sweep_eval": _eval(0.75, 0.45),
        }
    except Exception as exc:
        nli_summary = {"error": str(exc)}

    return {
        "key_merge": {
            "configured_KEY_MERGE_MIN": k_min,
            "should_merge_pairs": len(SHOULD_MERGE_PAIRS),
            "should_not_merge_pairs": len(SHOULD_NOT_MERGE_PAIRS),
            "min_should_merge_score": min_should,
            "max_should_not_merge_score": max_should_not,
            "separation_margin": round(min_should - max_should_not, 4),
        },
        "nli_critic": nli_summary,
    }


def collect_facts(
    output_path: Path,
    api_url: str = "http://localhost:8000",
    run_pytest: bool = True,
) -> dict[str, Any]:
    """Collect all architectural facts and write formatted JSON to `output_path`."""
    logger.info("Collecting metadata & repo layout...")
    meta = _collect_meta()
    repo_layout = _collect_repo_layout()
    tech_stack = _collect_technology_stack()

    logger.info("Parsing Python AST dependency graph, constants, and env vars...")
    modules, edges, constants, env_usages = _collect_ast_modules_and_constants()
    env_table = _collect_env_table(env_usages)

    logger.info("Introspecting live Postgres schema...")
    db_schema = _collect_database_schema()
    meta["postgres_version"] = db_schema.get("postgres_version")
    meta["alembic_version"] = db_schema.get("alembic_version")

    logger.info("Fetching live OpenAPI schema from %s...", api_url)
    openapi = _collect_openapi(api_url)

    logger.info("Introspecting Pydantic v2 schemas...")
    pydantic_schemas = _collect_pydantic_schemas()

    logger.info("Inspecting frontend routes, components, and API client...")
    frontend = _collect_frontend_inventory()

    logger.info("Collecting test suite inventory & running pytest...")
    tests_info = _collect_tests(run_pytest=run_pytest)

    logger.info("Extracting verbatim SQL/ORM and calibration metrics...")
    code_excerpts = _collect_code_excerpts()
    calibration = _collect_calibration_metrics()

    logger.info("Capturing pipeline samples...")
    samples = _collect_samples(api_url)

    facts: dict[str, Any] = {
        "meta": meta,
        "repo_layout": repo_layout,
        "technology_stack": tech_stack,
        "module_dependency_graph": {
            "modules": modules,
            "edges": edges,
        },
        "database_schema": db_schema,
        "openapi": openapi,
        "configuration": env_table,
        "constants_and_regexes": constants,
        "pydantic_schemas": pydantic_schemas,
        "tests": tests_info,
        "frontend": frontend,
        "code_excerpts": code_excerpts,
        "calibration": calibration,
        "samples": samples,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
    logger.info("Wrote architecture facts to %s (%d bytes)", output_path, output_path.stat().st_size)
    return facts


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Collect TruthGuard low-level architecture facts.")
    parser.add_argument(
        "--output",
        default=str(_REPO_ROOT / "DOCUMENTS" / "architecture" / "facts.json"),
        help="Output path for facts.json",
    )
    parser.add_argument("--api-url", default="http://localhost:8000", help="Running FastAPI base URL")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip running pytest (debug only)")
    args = parser.parse_args()

    collect_facts(
        output_path=Path(args.output),
        api_url=args.api_url.rstrip("/"),
        run_pytest=not args.skip_pytest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
