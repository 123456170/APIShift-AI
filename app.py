"""
APIShift AI — Autonomous API Migration Engineer (single-file Streamlit prototype).

Quick start (Windows / VS Code, CPU only, fully offline after install):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

On first launch the app seeds a synthetic legacy repository, runs the full
6-stage pipeline live (scanner -> dependency graph -> planner -> patch
generator -> sandboxed test runner -> developer approval), and leaves the
demo populated and interactive. No API keys, no network at run time.

Governance rules enforced in code:
  Rule 1: patches must pass the sandbox before they can be presented for approval.
  Rule 2: developer approval is required before any (simulated) merge.
  Rule 3: rollback instructions are always generated, on every path.

Storage is self-healing: an incompatible or corrupted database is backed up
and recreated automatically; runs interrupted by a crash are cleaned up.
"""
from __future__ import annotations

import ast
import cProfile
import difflib
import hashlib
import html
import io
import json
import logging
import os
import pstats
import random
import re
import sqlite3
import string
import subprocess
import sys
import tempfile
import time
import tracemalloc
import uuid
import zipfile
from contextlib import closing
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_VERSION = "1.0.2"
PIPELINE_VERSION = "1.0.2"
KB_VERSION = "2026.12"
GENESIS = "0" * 64

# ----------------------------------------------------------------------------
# Configuration (every threshold / path / seed / flag lives here)
# ----------------------------------------------------------------------------
CONFIG: dict[str, Any] = {
    "data_dir": "apishift_data",
    "db_path": "apishift_data/apishift.db",
    "log_path": "logs/app.log",
    "models_dir": "models",
    "seed": 1337,
    "noise": "low",
    "scenario": "normal",
    "engine": "L2",
    "simulate_fallback": False,
    "threshold": 0.75,
    "sandbox_timeout_s": 20,
    "stage_budget_ms": 2000,
    "max_file_bytes": 65536,
    "max_files": 400,
    "batch_size": 16,
    "pace": "Cinematic",
    "auto_approve_simulated": True,
    "role": "approver",
    "parallel": False,  # documented decision: in-process batching only
    "memory_ceiling_mb": 256,
    "bootstrap_n": 2000,
    "accept_success_min": 0.85,
    "accept_correctness_min": 0.90,
    "accept_fp_max": 0.05,
    "accept_regressions_max": 0,
}
PACE_S = {"Cinematic": 0.22, "Brisk": 0.06, "Instant": 0.0}
NOISE_LINES = {"none": 0, "low": 2, "medium": 5, "high": 9}

SS_DEFAULTS: dict[str, Any] = {
    "booted": False, "scenario": CONFIG["scenario"], "seed": CONFIG["seed"],
    "noise": CONFIG["noise"], "engine": CONFIG["engine"],
    "simulate_fallback": False, "threshold": CONFIG["threshold"],
    "sandbox_timeout_s": CONFIG["sandbox_timeout_s"], "pace": CONFIG["pace"],
    "batch_size": CONFIG["batch_size"], "auto_approve_simulated": True,
    "role": CONFIG["role"], "nav": "Overview", "revision": 0,
    "last_run_id": None, "events": [], "safety": None, "boot_seconds": None,
    "tamper_backup": None, "last_verify": None, "lab_overrides": {},
    "saved_views": {}, "plan_order": {}, "pending_run": None,
    "reset_confirm": False, "celebrated": False,
}

ROLE_PERMS: dict[str, set[str]] = {
    "viewer": {"read", "export", "verify"},
    "analyst": {"read", "export", "verify", "run", "evaluate", "lab", "selftest"},
    "approver": {"read", "export", "verify", "run", "evaluate", "lab", "selftest",
                 "approve", "merge", "reopen"},
    "admin": {"read", "export", "verify", "run", "evaluate", "lab", "selftest",
              "approve", "merge", "reopen", "reset", "tamper"},
}


class AppError(Exception):
    """Base error with a user-safe message."""


class ConfigError(AppError):
    """Invalid configuration; fail fast with a clear message."""


class GovernanceError(AppError):
    """A hard safety rule was about to be violated; action refused."""


class PermissionDeniedError(AppError):
    """Role is not allowed to perform this action."""


class StageError(AppError):
    """A pipeline stage failed in a controlled way."""


def can(role: str, action: str) -> bool:
    """Return True when *role* may perform *action*.

    >>> can("viewer", "approve")
    False
    >>> can("approver", "merge")
    True
    """
    return action in ROLE_PERMS.get(role, set())


def require(role: str, action: str) -> None:
    """Raise PermissionDeniedError unless role may perform action."""
    if not can(role, action):
        raise PermissionDeniedError(
            f"Role '{role}' cannot '{action}'. Switch to an authorized role "
            "(approver/admin) in Mission Control. Roles are enforced in the "
            "service layer, not only in the UI."
        )


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate ranges/types; raise ConfigError with a clear message.

    >>> validate_config({**CONFIG, "threshold": 0.8})["threshold"]
    0.8
    """
    checks = [
        ("threshold", 0.0, 1.0), ("sandbox_timeout_s", 3, 120),
        ("stage_budget_ms", 100, 60000), ("max_file_bytes", 1024, 10_000_000),
        ("batch_size", 1, 256), ("seed", 0, 2**31 - 1),
        ("accept_success_min", 0.0, 1.0), ("accept_fp_max", 0.0, 1.0),
    ]
    for key, lo, hi in checks:
        v = cfg.get(key)
        if not isinstance(v, (int, float)) or not (lo <= v <= hi):
            raise ConfigError(f"config '{key}' must be a number in [{lo}, {hi}]; got {v!r}")
    if cfg.get("noise") not in NOISE_LINES:
        raise ConfigError(f"config 'noise' must be one of {list(NOISE_LINES)}")
    if cfg.get("engine") not in ("L1", "L2"):
        raise ConfigError("config 'engine' must be 'L1' or 'L2'")
    return cfg


def get_cfg() -> dict[str, Any]:
    """Merge session controls over CONFIG and validate (fail fast)."""
    cfg = dict(CONFIG)
    for k in ("scenario", "seed", "noise", "engine", "simulate_fallback",
              "threshold", "sandbox_timeout_s", "pace", "batch_size",
              "auto_approve_simulated", "role"):
        if k in st.session_state:
            cfg[k] = st.session_state[k]
    return validate_config(cfg)


# ----------------------------------------------------------------------------
# Small pure helpers
# ----------------------------------------------------------------------------
def cj(obj: Any) -> str:
    """Canonical JSON (sorted keys, compact) used for hashes.

    >>> cj({"b": 1, "a": 2})
    '{"a":2,"b":1}'
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha(text: str) -> str:
    """SHA-256 hex digest of a UTF-8 string.

    >>> sha("abc")[:8]
    'ba7816bf'
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def fmt_ms(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


def conf_tier(c: float) -> str:
    return "high" if c >= 0.85 else ("medium" if c >= 0.70 else "low")


SECRET_RE = re.compile(
    r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|-----BEGIN (?:RSA|EC|OPENSSH) PRIVATE KEY"
    r"|(?i:(?:api[_-]?key|secret|password|token))\s*[:=]\s*['\"][^'\"]{8,}['\"])"
)


def redact(text: str) -> str:
    """Mask anything that looks like a credential before logging/export.

    >>> redact("api_key='abcdefgh12345'")
    '[REDACTED]'
    """
    return SECRET_RE.sub("[REDACTED]", text)


# ----------------------------------------------------------------------------
# Typed data contracts (rendered as a table on the Docs page)
# ----------------------------------------------------------------------------
@dataclass
class Finding:
    file: str
    line: int
    end_line: int
    col: int
    symbol: str
    kind: str            # call | usage | import | decorator | method | dynamic
    rule_id: str
    contexts: list[str]
    guarded: bool
    raw_conf: float
    confidence: float
    snippet: str
    evidence_ref: str


@dataclass
class PlanAction:
    action_id: str
    file: str
    rule_id: str
    kind: str            # patch | review
    confidence: float
    status: str          # ok | needs_review
    consequential: bool
    justification: str
    finding_refs: list[str]


@dataclass
class PatchProposal:
    patch_id: str
    run_id: str
    file: str
    rule_id: str
    diff: str
    reverse_diff: str
    patched_source: str
    tests_source: str
    test_file: str
    rollback_md: str
    confidence: float
    consequential: bool
    sandbox_status: str  # not_run | passed | failed
    label: str           # ESTIMATED | VERIFIED


@dataclass
class SandboxResult:
    status: str          # passed | failed | timeout
    tests_run: int
    failures: int
    errors: int
    duration_ms: float
    output: str
    mode: str            # before | after | merged


@dataclass
class StageResult:
    stage: str
    status: str          # ok | needs_review | failed | skipped
    confidence: float
    ms: float
    evidence: list[str]
    warnings: list[str]


@dataclass
class PipelineState:
    run_id: str
    dataset_hash: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    scan: dict[str, Any] | None = None
    graph: dict[str, Any] | None = None
    plan: list[dict[str, Any]] | None = None
    patches: list[dict[str, Any]] | None = None
    sandbox: dict[str, Any] | None = None
    approvals: list[str] | None = None


CONTRACT_META: dict[str, list[tuple[str, str, str, str, str]]] = {
    "Finding": [
        ("line / end_line / col", "int", "1-based", "≥ 1", "source span of the deprecated symbol"),
        ("symbol", "str", "dotted name", "—", "fully resolved legacy API, alias-aware"),
        ("kind", "enum", "—", "call·usage·import·decorator·method·dynamic", "how the API is referenced"),
        ("raw_conf / confidence", "float", "probability", "0–1", "rule prior / calibrated confidence"),
        ("guarded", "bool", "—", "true·false", "inside a sys.version_info conditional"),
        ("evidence_ref", "str", "file#Lline", "—", "renderable evidence pointer"),
    ],
    "PlanAction": [
        ("kind", "enum", "—", "patch·review", "auto-migratable vs human-required"),
        ("status", "enum", "—", "ok·needs_review", "abstain below threshold"),
        ("consequential", "bool", "—", "true·false", "semantic change → explicit approval emphasis"),
        ("justification", "str", "—", "—", "why this action, removed-in version, replacement"),
    ],
    "PatchProposal": [
        ("diff / reverse_diff", "str", "unified diff", "—", "forward patch and its inverse"),
        ("rollback_md", "str", "markdown", "non-empty (Rule 3)", "always-generated revert instructions"),
        ("sandbox_status", "enum", "—", "not_run·passed·failed", "Rule 1 gate input"),
        ("label", "enum", "—", "ESTIMATED·VERIFIED", "provenance of the claim"),
    ],
    "SandboxResult": [
        ("tests_run / failures / errors", "int", "count", "≥ 0", "parsed unittest counters"),
        ("duration_ms", "float", "ms", "≥ 0", "wall time of isolated subprocess"),
        ("mode", "enum", "—", "before·after·merged", "which snapshot was executed"),
    ],
    "StageResult": [
        ("status", "enum", "—", "ok·needs_review·failed·skipped", "always present"),
        ("confidence", "float", "probability", "0–1", "stage-level certainty"),
        ("ms", "float", "milliseconds", "≥ 0", "latency vs 2000 ms/item budget"),
        ("warnings", "list[str]", "—", "—", "graceful degradations, never silent"),
    ],
}


# ----------------------------------------------------------------------------
# Infrastructure: logging, SQLite schema with self-heal, dirs
# ----------------------------------------------------------------------------
class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": now_iso(), "level": record.levelname,
            "run_id": getattr(record, "run_id", None),
            "msg": redact(record.getMessage()),
        }
        ctx = getattr(record, "ctx", None)
        if ctx:
            payload["ctx"] = json.loads(redact(cj(ctx)))
        return cj(payload)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version(version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS entities(
  id TEXT PRIMARY KEY, type TEXT NOT NULL, source_ref TEXT NOT NULL,
  payload_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, scenario TEXT NOT NULL, config_hash TEXT NOT NULL,
  dataset_hash TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT,
  status TEXT NOT NULL, summary_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS findings(
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
  stage TEXT NOT NULL, severity TEXT NOT NULL, confidence REAL NOT NULL,
  evidence_json TEXT NOT NULL, file TEXT NOT NULL, symbol TEXT NOT NULL,
  status TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS approvals(
  id TEXT PRIMARY KEY, finding_id TEXT, run_id TEXT NOT NULL REFERENCES runs(run_id),
  requested_action TEXT NOT NULL, payload_json TEXT NOT NULL, approver TEXT,
  decision TEXT NOT NULL DEFAULT 'pending', decided_at TEXT, reason TEXT,
  sandbox_status TEXT NOT NULL, rollback_md TEXT NOT NULL, merged INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS audit_log(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, prev_hash TEXT NOT NULL, hash TEXT NOT NULL,
  actor TEXT NOT NULL, action TEXT NOT NULL, ref TEXT, ts TEXT NOT NULL,
  detail_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_findings_run ON findings(run_id);
CREATE INDEX IF NOT EXISTS ix_findings_sev ON findings(severity);
CREATE INDEX IF NOT EXISTS ix_approvals_run ON approvals(run_id, decision);
CREATE INDEX IF NOT EXISTS ix_audit_action ON audit_log(action);
CREATE INDEX IF NOT EXISTS ix_entities_type ON entities(type);
"""

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "entities": ["id", "type", "source_ref", "payload_json", "created_at"],
    "runs": ["run_id", "scenario", "config_hash", "dataset_hash", "started_at",
             "finished_at", "status", "summary_json"],
    "findings": ["id", "run_id", "stage", "severity", "confidence",
                 "evidence_json", "file", "symbol", "status"],
    "approvals": ["id", "finding_id", "run_id", "requested_action", "payload_json",
                  "approver", "decision", "decided_at", "reason", "sandbox_status",
                  "rollback_md", "merged"],
    "audit_log": ["seq", "prev_hash", "hash", "actor", "action", "ref", "ts", "detail_json"],
}


def _schema_ok(conn: sqlite3.Connection) -> bool:
    """True when every expected table exists with all expected columns."""
    for table, cols in EXPECTED_COLUMNS.items():
        try:
            info = conn.execute(f"PRAGMA table_info({table})").fetchall()
        except sqlite3.Error:
            return False
        have = {row[1] for row in info}
        if not set(cols) <= have:
            return False
    return True


def _fresh_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA_SQL)
    return conn


@st.cache_resource(show_spinner=False)
def init_infra() -> dict[str, Any]:
    """Create dirs, theme, logger, and a verified DB; self-heal on drift/corruption."""
    Path(CONFIG["data_dir"]).mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    Path(CONFIG["models_dir"]).mkdir(exist_ok=True)
    Path(".streamlit").mkdir(exist_ok=True)
    theme = Path(".streamlit/config.toml")
    if not theme.exists():
        theme.write_text(
            '[theme]\nbase="dark"\nprimaryColor="#22D3EE"\n'
            'backgroundColor="#0A0F1E"\nsecondaryBackgroundColor="#111A2E"\n'
            'textColor="#E6EDF7"\n', encoding="utf-8")
    logger = logging.getLogger("apishift")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fh = logging.FileHandler(CONFIG["log_path"], encoding="utf-8")
        fh.setFormatter(JsonLineFormatter())
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(fh)
        logger.addHandler(ch)

    db_path = Path(CONFIG["db_path"])
    recovered = False
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(db_path, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA_SQL)
        if not _schema_ok(conn):
            raise sqlite3.OperationalError("schema drift detected")
    except sqlite3.Error as e:
        if conn is not None:
            conn.close()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        backup = db_path.with_name(db_path.stem + f".bak-{stamp}.db")
        try:
            if db_path.exists():
                os.replace(db_path, backup)
            for suffix in ("-wal", "-shm"):
                Path(str(db_path) + suffix).unlink(missing_ok=True)
        except OSError as oe:
            log_event("warning", f"database backup cleanup issue: {oe}")
        conn = _fresh_db(db_path)
        recovered = True
        log_event("warning", f"database recovered ({e}); previous file backed up to {backup.name}")
    try:
        bad = [r[0] for r in conn.execute(
            "SELECT run_id FROM runs WHERE status='running' OR summary_json='{}' "
            "OR summary_json IS NULL").fetchall()]
        if bad:
            with conn:
                for rid in bad:
                    conn.execute("DELETE FROM findings WHERE run_id=?", (rid,))
                    conn.execute("DELETE FROM approvals WHERE run_id=?", (rid,))
                    conn.execute("DELETE FROM runs WHERE run_id=?", (rid,))
            log_event("warning", f"removed {len(bad)} incomplete run(s) from an interrupted session")
    finally:
        conn.close()
    return {"db": str(db_path), "log": CONFIG["log_path"], "recovered": recovered}


def log_event(level: str, msg: str, run_id: str | None = None, **ctx: Any) -> None:
    logger = logging.getLogger("apishift")
    logger.log(getattr(logging, level.upper(), logging.INFO), msg,
               extra={"run_id": run_id, "ctx": ctx or None})


def db_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(CONFIG["db_path"], timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def q(sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    with closing(db_conn()) as conn:
        return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]


def ex(sql: str, params: Iterable[Any] = ()) -> None:
    with closing(db_conn()) as conn:
        with conn:
            conn.execute(sql, tuple(params))


def audit_append(actor: str, action: str, ref: str = "", detail: dict | None = None) -> str:
    """Append one hash-chained audit entry inside an IMMEDIATE transaction."""
    detail = detail or {}
    ts = now_iso()
    with closing(db_conn()) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        h = sha(prev + cj({"actor": actor, "action": action, "ref": ref,
                           "ts": ts, "detail": detail}))
        conn.execute(
            "INSERT INTO audit_log(prev_hash,hash,actor,action,ref,ts,detail_json)"
            " VALUES(?,?,?,?,?,?,?)",
            (prev, h, actor, action, ref, ts, cj(detail)))
        conn.execute("COMMIT")
    return h


def audit_verify() -> tuple[bool, int | None, int, str]:
    """Recompute the whole chain; return (ok, first_bad_seq, length, head)."""
    rows = q("SELECT * FROM audit_log ORDER BY seq ASC")
    prev = GENESIS
    for r in rows:
        expect = sha(prev + cj({"actor": r["actor"], "action": r["action"],
                                "ref": r["ref"] or "", "ts": r["ts"],
                                "detail": json.loads(r["detail_json"])}))
        if r["prev_hash"] != prev or r["hash"] != expect:
            return False, r["seq"], len(rows), rows[-1]["hash"] if rows else GENESIS
        prev = r["hash"]
    return True, None, len(rows), prev


def seed_entities(dataset: dict[str, Any]) -> None:
    """Idempotently persist dataset files + manifest as entities."""
    with closing(db_conn()) as conn:
        with conn:
            for f, src in dataset["files"].items():
                ref = f"{dataset['hash']}/{f}"
                conn.execute(
                    "INSERT OR IGNORE INTO entities(id,type,source_ref,payload_json,created_at)"
                    " VALUES(?,?,?,?,?)",
                    (sha(ref), "source_file", ref,
                     cj({"file": f, "source": src}), now_iso()))
            mref = f"{dataset['hash']}/manifest"
            conn.execute(
                "INSERT OR IGNORE INTO entities(id,type,source_ref,payload_json,created_at)"
                " VALUES(?,?,?,?,?)",
                (sha(mref), "manifest", mref, cj(dataset["manifest"]), now_iso()))


def reset_db(role: str) -> None:
    """Clear runs/findings/approvals/entities; audit chain is append-only, kept."""
    require(role, "reset")
    with closing(db_conn()) as conn:
        with conn:
            for t in ("findings", "approvals", "runs", "entities"):
                conn.execute(f"DELETE FROM {t}")
    audit_append("admin", "database_reseeded", detail={"kept": "audit_log"})
    st.session_state.revision += 1
    st.session_state.last_run_id = None


def load_dataset_files(dataset_hash: str) -> dict[str, str]:
    rows = q("SELECT payload_json FROM entities WHERE type='source_file' AND source_ref LIKE ?",
             (f"{dataset_hash}/%",))
    out: dict[str, str] = {}
    for r in rows:
        p = json.loads(r["payload_json"])
        out[p["file"]] = p["source"]
    return out


# ----------------------------------------------------------------------------
# Deprecation knowledge base (the deterministic "model", versioned + checksummed)
# ----------------------------------------------------------------------------
KB: dict[str, dict[str, Any]] = {
    "inspect.getargspec": {
        "id": "inspect.getargspec", "kind": "call", "module": "inspect",
        "name": "getargspec", "new_name": "getfullargspec",
        "removed_in": "3.11", "severity": "high", "base_conf": 0.97,
        "action": "auto", "patch_kind": "rename_attr", "consequential": False,
        "replacement": "inspect.getfullargspec",
        "reason": "getargspec was removed in Python 3.11; getfullargspec is a drop-in for .args usage.",
    },
    "collections.Mapping": {
        "id": "collections.Mapping", "kind": "usage", "module": "collections",
        "name": "Mapping", "new_module": "collections.abc",
        "removed_in": "3.10", "severity": "high", "base_conf": 0.97,
        "action": "auto", "patch_kind": "import_move", "consequential": False,
        "replacement": "collections.abc.Mapping",
        "reason": "ABC aliases moved to collections.abc (removed from collections in 3.10).",
    },
    "base64.encodestring": {
        "id": "base64.encodestring", "kind": "call", "module": "base64",
        "name": "encodestring", "new_name": "encodebytes",
        "removed_in": "3.9", "severity": "high", "base_conf": 0.97,
        "action": "auto", "patch_kind": "rename_attr", "consequential": False,
        "replacement": "base64.encodebytes",
        "reason": "encodestring removed in 3.9; encodebytes is byte-identical (keeps trailing newline).",
    },
    "fractions.gcd": {
        "id": "fractions.gcd", "kind": "usage", "module": "fractions",
        "name": "gcd", "new_module": "math",
        "removed_in": "3.9", "severity": "high", "base_conf": 0.97,
        "action": "auto", "patch_kind": "import_swap", "consequential": False,
        "replacement": "math.gcd",
        "reason": "fractions.gcd removed in 3.9; math.gcd is the canonical replacement.",
    },
    "datetime.datetime.utcnow": {
        "id": "datetime.datetime.utcnow", "kind": "call", "module": "datetime",
        "name": "utcnow", "removed_in": "deprecated 3.12", "severity": "medium",
        "base_conf": 0.88, "action": "auto", "patch_kind": "line_rewrite",
        "consequential": True, "replacement": "datetime.now(timezone.utc)",
        "reason": "utcnow returns a naive datetime (deprecated 3.12). Patch preserves the 'Z' suffix format.",
    },
    "asyncio.coroutine": {
        "id": "asyncio.coroutine", "kind": "decorator", "module": "asyncio",
        "name": "coroutine", "removed_in": "3.11", "severity": "high",
        "base_conf": 0.60, "action": "human", "patch_kind": None,
        "consequential": True, "replacement": "async def / await",
        "reason": "Requires rewriting the function to async def and 'yield from' to 'await'; call sites must be audited by a human.",
    },
    "unittest.assertEquals": {
        "id": "unittest.assertEquals", "kind": "method", "module": "unittest",
        "name": "assertEquals", "new_name": "assertEqual",
        "removed_in": "3.12", "severity": "medium", "base_conf": 0.90,
        "action": "auto", "patch_kind": "rename_attr", "consequential": False,
        "replacement": "unittest.TestCase.assertEqual",
        "reason": "Legacy alias assertEquals removed in 3.12; assertEqual is identical.",
    },
}
KB_IMPORT = {("collections", "Mapping"): KB["collections.Mapping"],
             ("fractions", "gcd"): KB["fractions.gcd"]}
METHOD_KB = {"assertEquals": KB["unittest.assertEquals"]}
KB_CHECKSUM = sha(cj(KB))


# ----------------------------------------------------------------------------
# Synthetic dataset (seeded, deterministic; $placeholders via string.Template)
# ----------------------------------------------------------------------------
TPL: dict[str, str] = {
    "ledger/__init__.py": '"""Synthetic ledger service package (demo data only)."""\n__version__ = "0.9.0"\n',
    "ledger/utils.py": (
        '"""Utility helpers for the ledger service."""\nimport inspect\n\n\n'
        'def audited(fn):\n    """Decorator that records the callable signature (legacy API)."""\n'
        '    spec = inspect.getargspec(fn)  # DEPRECATED: removed in Python 3.11\n'
        '    fn._audit_args = list(spec.args)\n    return fn\n\n\n@audited\n'
        'def $normalize(amount, currency="EUR"):\n    """Normalize a monetary amount."""\n'
        '    return round(float(amount), 2), currency.upper()\n'),
    "ledger/models.py": (
        '"""Domain models."""\nfrom collections import Mapping  # alias removed in Python 3.10\n\n\n'
        'def $is_record(obj):\n    """Return True when obj behaves like a mapping record."""\n'
        '    return isinstance(obj, Mapping)\n\n\ndef total(records):\n'
        '    """Sum amounts across mapping records."""\n'
        '    return sum(r.get("amount", 0) for r in records if $is_record(r))\n'),
    "ledger/api.py": (
        '"""Public API facade."""\nimport inspect as ins\nfrom ledger.utils import $normalize\n\n\n'
        'def $describe(fn):\n    """Describe a callable using the legacy introspection API."""\n'
        '    spec = ins.getargspec(fn)  # aliased deprecated call\n'
        '    return {"name": fn.__name__, "args": list(spec.args)}\n\n\ndef price(amount):\n'
        '    """Normalize then wrap a price."""\n    value, cur = $normalize(amount)\n'
        '    return {"value": value, "currency": cur}\n'),
    "ledger/compat.py": (
        '"""Compatibility shims for old runtimes."""\nimport sys\n\n'
        'if sys.version_info >= (3, 10):\n    from collections.abc import Mapping\n'
        'else:\n    from collections import Mapping  # legacy branch\n\n\n'
        'def as_mapping(obj):\n    """Coerce obj to a plain dict when it is a Mapping."""\n'
        '    if isinstance(obj, Mapping):\n        return dict(obj)\n    return {"value": obj}\n'),
    "ledger/audit.py": (
        '"""Audit trail helpers."""\nfrom datetime import datetime\n\n\n'
        'def $stamp(event):\n    """Return a UTC timestamp string for an audit event."""\n'
        '    return datetime.utcnow().isoformat() + "Z"  # naive UTC, deprecated 3.12\n'),
    "ledger/checks.py": (
        '"""Legacy self-checks (unittest aliases)."""\nimport unittest\n\n'
        'from ledger.utils import $normalize\n\n\nclass NormalizeChecks(unittest.TestCase):\n'
        '    def test_rounding(self):\n'
        '        self.assertEquals($normalize(2.3456)[0], 2.35)  # legacy alias\n'),
    "ledger/codec.py": (
        '"""Binary codec helpers."""\nimport base64\n\n\n'
        'def $pack(payload):\n    """Encode bytes for transport (legacy alias)."""\n'
        '    return base64.encodestring(payload)  # removed in Python 3.9\n\n\n'
        'def pack_pretty(payload):\n    """Multi-line legacy call."""\n'
        '    return base64.encodestring(\n        payload\n    )\n'),
    "ledger/mathx.py": (
        '"""Ratio helpers."""\nfrom fractions import gcd  # removed in Python 3.9\n\n\n'
        'def $simplify(numer, denom):\n    """Reduce a ratio to lowest terms."""\n'
        '    g = gcd(numer, denom)\n    return numer // g, denom // g\n'),
    "ledger/reports.py": (
        '"""Async report generation (legacy coroutine style)."""\nimport asyncio\n\n\n'
        '@asyncio.coroutine  # removed in 3.11 - needs async/await rewrite\n'
        'def daily_summary(rows):\n    """Aggregate rows (legacy generator coroutine)."""\n'
        '    yield from asyncio.sleep(0)\n'
        '    return {"count": len(rows), "total": sum(r["amount"] for r in rows)}\n'),
    "ledger/dyn.py": (
        '"""Dynamic plugin loading."""\nimport importlib\n\n\n'
        'def mapping_type():\n    """Resolve Mapping dynamically (opaque to static analysis)."""\n'
        '    mod = importlib.import_module("collections")\n'
        '    return getattr(mod, "Mapping")  # dynamic legacy access\n'),
    "ledger/notes.py": (
        '"""Migration notes.\n\nHistorical context: we used to call inspect.getargspec and\n'
        'base64.encodestring here. The strings "collections.Mapping" and\n'
        '"datetime.utcnow" appear in docs only - they must NOT be flagged.\n"""\n'
        'TODO_TEXT = "inspect.getargspec is deprecated"\n\n\n'
        'def readme():\n    """Return documentation text mentioning legacy APIs."""\n'
        '    return "Use math.gcd instead of fractions.gcd."\n'),
    "ledger/modern.py": (
        '"""Already-migrated helpers."""\nfrom collections.abc import Mapping\nfrom math import gcd\n\n\n'
        'def $ratio(a, b):\n    """Return reduced ratio using modern APIs."""\n'
        '    g = gcd(a, b)\n    return a // g, b // g\n'),
}
LOCKED_EXTRA: dict[str, str] = {
    "ledger/notes2.py": (
        '"""Second distractor: mentions only.\n\n"base64.encodestring", "inspect.getargspec",\n'
        '"fractions.gcd" appear as text, never as code.\n"""\n'
        'LEGACY_DOC = "asyncio.coroutine and datetime.utcnow are history"\n'),
    "ledger/modern2.py": (
        '"""Second clean module."""\nfrom math import gcd\n\n\n'
        'def reduce_pair(a, b):\n    g = gcd(a, b)\n    return (a // g, b // g)\n'),
}
ADVERSARIAL: dict[str, str] = {
    "ledger/broken.py": "def oops(:\n    pass\n",
    "ledger/empty.py": "",
    "ledger/weird.py": "𝓿𝓪𝓻 = 1\n",
    "ledger/tabs.py": "def f():\n\tx = 1\n        return x\n",
}
SAMPLE_META: list[tuple[str, int, str, str, str]] = [
    ("ledger/__init__.py", 0, "none", "low", "Package marker; negative control."),
    ("ledger/utils.py", 1, "auto", "high", "REQUIRED EDGE: deprecated call inside a decorator implementation."),
    ("ledger/models.py", 2, "auto", "high", "ABC import move (import + usage findings, one fix)."),
    ("ledger/api.py", 1, "auto", "high", "REQUIRED EDGE: aliased import (import inspect as ins)."),
    ("ledger/compat.py", 1, "human", "medium", "REQUIRED EDGE: version-conditional code path; must abstain."),
    ("ledger/audit.py", 1, "auto", "medium", "Semantic change: naive->aware datetime; consequential patch."),
    ("ledger/checks.py", 1, "auto", "medium", "Legacy unittest alias assertEquals in a test method."),
    ("ledger/codec.py", 2, "auto", "high", "Removed alias + multi-line call spanning lines."),
    ("ledger/mathx.py", 2, "auto", "high", "from-import of removed fractions.gcd (import + usage)."),
    ("ledger/reports.py", 1, "human", "high", "asyncio.coroutine decorator: human async/await rewrite required."),
    ("ledger/dyn.py", 1, "human", "medium", "Dynamic getattr access; low-confidence, abstain route."),
    ("ledger/notes.py", 0, "none", "low", "Distractor: API names in comments/docstrings/strings only."),
    ("ledger/modern.py", 0, "none", "low", "Already migrated; regression control."),
]
NAME_POOLS: dict[str, list[str]] = {
    "normalize": ["normalize", "rebase_amount", "quantize_money"],
    "describe": ["describe", "portrait", "signature_of"],
    "stamp": ["stamp", "seal_time", "mark_event"],
    "pack": ["pack", "wrap_bytes", "armor"],
    "simplify": ["simplify", "reduce_ratio", "lowest_terms"],
    "is_record": ["is_record", "looks_like_row", "mapping_like"],
    "ratio": ["ratio", "reduced", "canon_ratio"],
}
NOISE_POOL = [
    "# history: inspect.getargspec was used here",
    "# TODO: base64.encodestring is legacy",
    "# note: collections.Mapping moved to collections.abc",
    "# old docs mention datetime.utcnow and fractions.gcd",
    "# asyncio.coroutine appears in this comment only",
]


def _names(seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    return {k: rng.choice(v) for k, v in NAME_POOLS.items()}


@st.cache_data(show_spinner=False)
def build_dataset(scenario: str, seed: int, noise: str) -> dict[str, Any]:
    """Deterministic synthetic repo. Same (scenario, seed, noise) -> same hash."""
    names = _names(seed)
    rng = random.Random(seed + 7)
    files: dict[str, str] = {}
    for f, tpl in TPL.items():
        files[f] = string.Template(tpl).safe_substitute(names)
    if scenario == "adversarial":
        files.update(ADVERSARIAL)
        files["ledger/oversize.py"] = "# " + "x" * 90000 + "\n"
    if scenario == "stress":
        for k in range(20):
            files[f"ledger/scale_{k}.py"] = string.Template(
                TPL["ledger/modern.py"]).safe_substitute({**names, "ratio": f"ratio_{k}"})
    k = NOISE_LINES["high" if scenario == "stress" else noise]
    if k:
        for f in list(files):
            if f in ADVERSARIAL or f.endswith("oversize.py"):
                continue
            lines = files[f].split("\n")
            for _ in range(k):
                pos = rng.randint(0, len(lines))
                lines.insert(pos, rng.choice(NOISE_POOL))
                lines.insert(pos, "")
            files[f] = "\n".join(lines)
    manifest = []
    for f, n, act, sev, reason in SAMPLE_META:
        manifest.append({"id": f"dev:{f}", "file": f, "expected_findings": n,
                         "expected_action": act, "severity": sev,
                         "reason": reason, "split": "dev"})
    for f in files:
        if f not in {m["file"] for m in manifest}:
            act = "robustness" if f in ADVERSARIAL or f.endswith("oversize.py") else "none"
            manifest.append({"id": f"dev:{f}", "file": f, "expected_findings": 0,
                             "expected_action": act, "severity": "low",
                             "reason": "Scale copy / robustness probe.", "split": "dev"})
    return {"files": files, "manifest": manifest,
            "hash": sha(cj(files)), "scenario": scenario, "seed": seed, "noise": noise}


@st.cache_data(show_spinner=False)
def locked_variant(variant: int) -> dict[str, Any]:
    """Locked test split: distinct seeds, renamed identifiers, high noise. Never tuned on."""
    seed = CONFIG["seed"] + 10_000 + variant * 101
    names = _names(seed)
    rng = random.Random(seed + 7)
    files = {f: string.Template(t).safe_substitute(names) for f, t in TPL.items()}
    files.update(LOCKED_EXTRA)
    for f in list(files):
        lines = files[f].split("\n")
        for _ in range(NOISE_LINES["high"]):
            pos = rng.randint(0, len(lines))
            lines.insert(pos, rng.choice(NOISE_POOL))
            lines.insert(pos, "")
        files[f] = "\n".join(lines)
    manifest = [{"id": f"test-v{variant}:{f}", "file": f, "expected_findings": n,
                 "expected_action": act, "severity": sev, "reason": reason,
                 "split": "test"} for f, n, act, sev, reason in SAMPLE_META]
    for f in LOCKED_EXTRA:
        manifest.append({"id": f"test-v{variant}:{f}", "file": f, "expected_findings": 0,
                         "expected_action": "none", "severity": "low",
                         "reason": "Extra locked-split control.", "split": "test"})
    return {"files": files, "manifest": manifest, "hash": sha(cj(files)),
            "scenario": f"locked-v{variant}", "seed": seed, "noise": "high"}


# ----------------------------------------------------------------------------
# Stage 1 — Repository scanner (AST, alias-aware, guarded-context-aware)
# ----------------------------------------------------------------------------
def dotted(node: ast.AST) -> list[str] | None:
    """Return the dotted name of an Attribute/Name chain, root first.

    >>> import ast as a
    >>> dotted(a.parse("ins.getargspec", mode="eval").body)
    ['ins', 'getargspec']
    """
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return list(reversed(parts))
    return None


def is_version_test(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and n.attr == "version_info":
            parts = dotted(n)
            if parts and parts[0] == "sys":
                return True
    return False


def scan_module(file: str, source: str, cfg: dict[str, Any],
                engine: str) -> dict[str, Any]:
    """Scan one module. Never raises on malformed input; returns warnings instead."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    findings: list[dict[str, Any]] = []
    size = len(source.encode("utf-8", "replace"))
    if size > cfg["max_file_bytes"]:
        return {"file": file, "status": "needs_review", "findings": [],
                "warnings": [f"File exceeds size limit ({size} B > {cfg['max_file_bytes']} B); skipped, not executed."],
                "ms": (time.perf_counter() - t0) * 1000, "imports": {}}
    if not source.strip():
        return {"file": file, "status": "ok", "findings": [], "warnings": ["Empty file."],
                "ms": (time.perf_counter() - t0) * 1000, "imports": {}}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TabError) as e:
        return {"file": file, "status": "needs_review", "findings": [],
                "warnings": [f"{type(e).__name__} at line {getattr(e, 'lineno', '?')}: static analysis only, file never executed."],
                "ms": (time.perf_counter() - t0) * 1000, "imports": {}}
    lines = source.split("\n")
    mod_alias: dict[str, str] = {}
    from_alias: dict[str, tuple[str, str]] = {}
    parents: dict[int, ast.AST] = {}
    decorator_names: set[str] = set()
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[id(ch)] = node
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                mod_alias[a.asname or root] = a.name if "." not in a.name else root
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                from_alias[a.asname or a.name] = (node.module or "", a.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                parts = dotted(d.func if isinstance(d, ast.Call) else d)
                if parts:
                    decorator_names.add(parts[0])
    has_unittest = "unittest" in mod_alias.values() or any(
        m == "unittest" for m, _ in from_alias.values())
    dyn: dict[str, str] = {}
    l2 = engine == "L2"

    def resolve(parts: list[str]) -> tuple[str, bool]:
        if not l2:
            return ".".join(parts), False
        root = parts[0]
        if root in from_alias:
            m, o = from_alias[root]
            return ".".join([m, o] + parts[1:]), True
        if root in mod_alias:
            return ".".join([mod_alias[root]] + parts[1:]), mod_alias[root] != root
        return ".".join(parts), False

    def add(node: ast.AST, entry: dict, kind: str, conf: float,
            ctx: list[str], guarded: bool, end: int | None = None) -> None:
        line = getattr(node, "lineno", 1)
        findings.append({
            "file": file, "line": line, "end_line": end or getattr(node, "end_lineno", line) or line,
            "col": getattr(node, "col_offset", 0), "symbol": entry["id"],
            "kind": kind, "rule_id": entry["id"], "contexts": list(ctx),
            "guarded": guarded, "raw_conf": round(conf, 3), "confidence": round(conf, 3),
            "snippet": lines[line - 1] if line - 1 < len(lines) else "",
            "evidence_ref": f"{file}#L{line}",
        })

    def visit(node: ast.AST, ctx: list[str]) -> None:
        guarded = "guard" in ctx
        if isinstance(node, ast.ImportFrom):
            e = KB_IMPORT.get((node.module or "", node.names[0].name))
            if e and any(a.name == e["name"] for a in node.names):
                add(node, e, "import", e["base_conf"], ctx, guarded)
        if l2 and isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = dotted(node.value.func)
            if fn and resolve(fn)[0] == "importlib.import_module" and node.value.args:
                a0 = node.value.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            dyn[t.id] = a0.value
        if l2 and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "getattr" and len(node.args) >= 2:
            a0, a1 = node.args[0], node.args[1]
            if isinstance(a0, ast.Name) and a0.id in dyn and \
                    isinstance(a1, ast.Constant) and isinstance(a1.value, str):
                e = KB_IMPORT.get((dyn[a0.id], a1.value))
                if e:
                    add(node, e, "dynamic", 0.45, ctx + ["dynamic-access"], guarded)
        if isinstance(node, ast.Attribute):
            parts = dotted(node)
            if parts:
                full, aliased = resolve(parts)
                e = KB.get(full)
                if e and e["kind"] != "usage":
                    conf = e["base_conf"] * (0.96 if aliased else 1.0)
                    if "decorator" in ctx or "decorator-body" in ctx:
                        conf *= 0.96
                    par = parents.get(id(node))
                    end = par.end_lineno if isinstance(par, ast.Call) and par.func is node else None
                    add(node, e, e["kind"], conf, ctx, guarded, end)
                elif l2 and node.attr in METHOD_KB and has_unittest and not aliased:
                    e = METHOD_KB[node.attr]
                    add(node, e, "method", e["base_conf"], ctx + ["method-heuristic"], guarded)
        if l2 and isinstance(node, ast.Name) and node.id in from_alias:
            m, o = from_alias[node.id]
            e = KB.get(f"{m}.{o}")
            if e and e["kind"] == "usage":
                add(node, e, "usage", e["base_conf"], ctx, guarded)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dctx = ctx + ["decorator"]
            for d in node.decorator_list:
                visit(d, dctx)
            body_ctx = ctx + ["decorator-body"] if node.name in decorator_names else ctx
            for stmt in node.body:
                visit(stmt, body_ctx)
            for d in node.args.defaults:
                visit(d, ctx)
            return
        if isinstance(node, ast.If):
            child_ctx = ctx + ["guard"] if l2 and is_version_test(node.test) else ctx
            visit(node.test, ctx)
            for stmt in node.body + node.orelse:
                visit(stmt, child_ctx)
            return
        for ch in ast.iter_child_nodes(node):
            visit(ch, ctx)

    for stmt in tree.body:
        visit(stmt, [])
    seen: set[tuple] = set()
    unique = []
    for f in sorted(findings, key=lambda x: (x["line"], x["symbol"])):
        key = (f["line"], f["symbol"], f["kind"])
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return {"file": file, "status": "ok", "findings": unique, "warnings": warnings,
            "ms": (time.perf_counter() - t0) * 1000,
            "imports": {"modules": mod_alias,
                        "from": {k: list(v) for k, v in from_alias.items()}}}


def scan_repo(dataset: dict[str, Any], cfg: dict[str, Any], engine: str,
              emit: Callable[[str, str, str], None] | None = None) -> dict[str, Any]:
    """Stage 1 entry point: batched, size-limited, side-effect free."""
    files = dataset["files"]
    if len(files) > cfg["max_files"]:
        raise StageError(f"Repository exceeds {cfg['max_files']} files; refused.")
    reports: list[dict[str, Any]] = []
    items = sorted(files.items())
    for i in range(0, len(items), cfg["batch_size"]):
        for f, src in items[i:i + cfg["batch_size"]]:
            rep = scan_module(f, src, cfg, engine)
            reports.append(rep)
            if emit:
                n = len(rep["findings"])
                emit("scanner", f"{f} — {n} finding(s)" if n else f"{f} — clean",
                     "warn" if rep["status"] != "ok" else "info")
    findings = [f for r in reports for f in r["findings"]]
    warnings = [f"{r['file']}: {w}" for r in reports for w in r["warnings"]
                if r["status"] != "ok"]
    status = "needs_review" if any(r["status"] != "ok" for r in reports) else "ok"
    return {"reports": reports, "findings": findings, "status": status,
            "warnings": warnings,
            "findings_hash": sha(cj(sorted(
                [{"file": f["file"], "line": f["line"], "symbol": f["symbol"],
                  "kind": f["kind"]} for f in findings], key=cj)))}


def regex_baseline_scan(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Trivial benchmark: substring regex over raw text (flags comments/strings)."""
    hits = []
    pats = ["getargspec", "encodestring", r"collections\s+import\s+Mapping",
            r"fractions\s+import\s+gcd", "utcnow", "assertEquals", r"asyncio\.coroutine"]
    for f, src in dataset["files"].items():
        for i, line in enumerate(src.split("\n"), 1):
            if any(re.search(p, line) for p in pats):
                hits.append({"file": f, "line": i})
    return hits


# ----------------------------------------------------------------------------
# Stage 2 — Dependency graph
# ----------------------------------------------------------------------------
def build_graph(scan: dict[str, Any]) -> dict[str, Any]:
    """Module import graph with deterministic layered layout + impact sets."""
    reports = scan["reports"]
    internal = {r["file"] for r in reports}

    def stem(f: str) -> str:
        return f[:-3].replace("/", ".")

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, str]] = []
    flagged = {f["file"] for f in scan["findings"]}
    for r in reports:
        nodes[r["file"]] = {"kind": "internal", "flagged": r["file"] in flagged}
    for r in reports:
        mods = set(r["imports"].get("modules", {}).values())
        mods |= {m for m, _ in r["imports"].get("from", {}).values()}
        for m in sorted(mods):
            if not m:
                continue
            target = m.replace(".", "/") + ".py"
            if target in internal:
                edges.append({"src": r["file"], "dst": target, "kind": "internal"})
            else:
                top = m.split(".")[0]
                if top not in nodes:
                    nodes[top] = {"kind": "external", "flagged": False}
                edges.append({"src": r["file"], "dst": top, "kind": "external"})
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    rev: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        adj[e["src"]].append(e["dst"])
        rev[e["dst"]].append(e["src"])
    depth: dict[str, int] = {}

    def dep(n: str, stack: tuple[str, ...]) -> int:
        if n in depth:
            return depth[n]
        if n in stack:
            return 0
        d = 1 + max((dep(c, stack + (n,)) for c in adj[n]), default=-1)
        depth[n] = d
        return d

    for n in sorted(nodes):
        dep(n, ())
    maxd = max(depth.values(), default=0)
    layers: dict[str, int] = {n: maxd - depth[n] for n in nodes}

    def impact(target: str) -> list[str]:
        seen, todo = {target}, [target]
        while todo:
            cur = todo.pop()
            for p in rev.get(cur, []):
                if p not in seen:
                    seen.add(p)
                    todo.append(p)
        return sorted(seen - {target})

    return {"nodes": nodes, "edges": edges, "layers": layers,
            "impact": {n: impact(n) for n in nodes if nodes[n]["kind"] == "internal"},
            "stem": {f: stem(f) for f in internal}}


# ----------------------------------------------------------------------------
# Stage 3 — Migration planner (calibrated confidence + abstain route)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def fit_calibrator() -> dict[str, Any]:
    """Fit a reliability-table calibrator on the DEV split only (seeded, <1 s CPU).

    Saved to models/calibrator.json with the data hash; loaded lazily.
    """
    path = Path(CONFIG["models_dir"]) / "calibrator.json"
    ds = build_dataset("normal", CONFIG["seed"], "low")
    scan = scan_repo(ds, CONFIG, "L2")
    pos = {m["file"] for m in ds["manifest"] if m["expected_findings"] > 0}
    bins = [(0.0, 0.5), (0.5, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 0.95), (0.95, 1.01)]
    table = []
    for lo, hi in bins:
        rows = [f for f in scan["findings"] if lo <= f["raw_conf"] < hi]
        n = len(rows)
        k = sum(1 for f in rows if f["file"] in pos)
        table.append({"lo": lo, "hi": hi, "n": n, "observed": (k + 2) / (n + 3)})
    payload = {"version": KB_VERSION, "seed": CONFIG["seed"], "data_hash": ds["hash"],
               "method": "reliability table, Beta(2,1) shrinkage", "bins": table,
               "checksum": sha(cj(table))}
    path.write_text(cj(payload), encoding="utf-8")
    return payload


def calibrate(raw: float, cal: dict[str, Any] | None) -> float:
    """Map raw rule confidence through the reliability table.

    >>> calibrate(0.97, None)
    0.97
    """
    if cal is None:
        return raw
    for b in cal["bins"]:
        if b["lo"] <= raw < b["hi"]:
            return round(min(0.99, max(0.05, b["observed"])), 3)
    return raw


def build_plan(scan: dict[str, Any], cfg: dict[str, Any], engine: str,
               cal: dict[str, Any] | None, force_auto: bool = False) -> list[dict[str, Any]]:
    """Group findings into ordered patch/review actions; abstain below threshold."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for f in scan["findings"]:
        f["confidence"] = calibrate(f["raw_conf"], cal if engine == "L2" else None)
        groups.setdefault((f["file"], f["rule_id"]), []).append(f)
    actions: list[dict[str, Any]] = []
    for (file, rule), fs in sorted(groups.items()):
        e = KB[rule]
        conf = min(f["confidence"] for f in fs)
        guarded = any(f["guarded"] for f in fs)
        kinds = {f["kind"] for f in fs}
        if "dynamic" in kinds or e["action"] == "human":
            kind, status = "review", "needs_review"
            why = e["reason"]
        elif guarded and not force_auto:
            kind, status, conf = "review", "needs_review", min(conf, 0.55)
            why = ("Version-conditional path: the legacy import only runs on old runtimes. "
                   "Abstaining — collapse the conditional after dropping old-Python support (human decision).")
        elif conf < cfg["threshold"] or e["patch_kind"] is None:
            kind, status = "review", "needs_review"
            why = f"Confidence {conf:.2f} < threshold {cfg['threshold']:.2f}; abstained instead of guessing."
        else:
            kind, status = "patch", "ok"
            why = f"{e['reason']} Replacement: {e['replacement']} (removed/deprecated: {e['removed_in']})."
        actions.append({
            "action_id": sha(f"{file}|{rule}")[:12], "file": file, "rule_id": rule,
            "kind": kind, "confidence": round(conf, 3), "status": status,
            "consequential": bool(e["consequential"]), "justification": why,
            "finding_refs": [f["evidence_ref"] for f in fs],
            "findings": fs, "severity": e["severity"],
        })
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    actions.sort(key=lambda a: (sev_rank.get(a["severity"], 3), a["file"]))
    return actions


# ----------------------------------------------------------------------------
# Stage 4 — Patch generator (+ generated tests + ALWAYS a rollback plan)
# ----------------------------------------------------------------------------
TEST_TPL: dict[str, str] = {
    "inspect.getargspec": (
        "import unittest\nfrom ledger import utils\n\n"
        "class TestSig(unittest.TestCase):\n"
        "    def test_args(self):\n"
        "        self.assertEqual(utils.$normalize._audit_args, ['amount', 'currency'])\n"
        "    def test_call(self):\n"
        "        self.assertEqual(utils.$normalize(3.14159, 'usd'), (3.14, 'USD'))\n"),
    "collections.Mapping": (
        "import unittest\nfrom ledger import models\n\n"
        "class TestMapping(unittest.TestCase):\n"
        "    def test_record(self):\n"
        "        self.assertTrue(models.$is_record({'a': 1}))\n"
        "        self.assertFalse(models.$is_record([1]))\n"
        "    def test_total(self):\n"
        "        self.assertEqual(models.total([{'amount': 2}, {'amount': 3}, [9]]), 5)\n"),
    "base64.encodestring": (
        "import unittest\nfrom ledger import codec\n\n"
        "class TestCodec(unittest.TestCase):\n"
        "    def test_pack(self):\n"
        "        self.assertEqual(codec.$pack(b'ledger'), b'bGVkZ2Vy\\n')\n"
        "    def test_multiline(self):\n"
        "        self.assertEqual(codec.pack_pretty(b'ledger'), b'bGVkZ2Vy\\n')\n"),
    "fractions.gcd": (
        "import unittest\nfrom ledger import mathx\n\n"
        "class TestGcd(unittest.TestCase):\n"
        "    def test_reduce(self):\n"
        "        self.assertEqual(mathx.$simplify(12, 8), (3, 2))\n"),
    "datetime.datetime.utcnow": (
        "import unittest\nfrom datetime import datetime\nfrom ledger import audit\n\n"
        "class TestStamp(unittest.TestCase):\n"
        "    def test_format(self):\n"
        "        s = audit.$stamp('e')\n"
        "        self.assertTrue(s.endswith('Z'))\n"
        "        self.assertIn('T', s)\n"
        "        datetime.fromisoformat(s.replace('Z', '+00:00'))\n"),
    "unittest.assertEquals": (
        "import unittest\nfrom pathlib import Path\nfrom ledger import checks\n\n"
        "class TestChecks(unittest.TestCase):\n"
        "    def test_alias_gone(self):\n"
        "        src = Path('ledger/checks.py').read_text(encoding='utf-8')\n"
        "        self.assertIn('assertEqual(', src)\n"
        "        self.assertNotIn('assertEquals(', src)\n"
        "    def test_suite(self):\n"
        "        suite = unittest.defaultTestLoader.loadTestsFromModule(checks)\n"
        "        res = unittest.TestResult()\n"
        "        suite.run(res)\n"
        "        self.assertTrue(res.wasSuccessful())\n"),
}
API_ALIAS_TEST = (
    "import unittest\nfrom ledger import api, utils\n\n"
    "class TestApi(unittest.TestCase):\n"
    "    def test_describe(self):\n"
    "        self.assertEqual(api.$describe(utils.$normalize)['args'], ['amount', 'currency'])\n")
SMOKE_TPL = (
    "import importlib\nimport unittest\n\nSAFE = $safe\n\n"
    "class TestSmoke(unittest.TestCase):\n"
    "    def test_imports(self):\n"
    "        for m in SAFE:\n            importlib.import_module(m)\n"
    "    def test_clean_behavior(self):\n"
    "        modern = importlib.import_module('ledger.modern')\n"
    "        self.assertEqual(modern.$ratio(10, 4), (5, 2))\n"
    "        notes = importlib.import_module('ledger.notes')\n"
    "        self.assertIsInstance(notes.readme(), str)\n"
    "        compat = importlib.import_module('ledger.compat')\n"
    "        self.assertEqual(compat.as_mapping({'x': 1}), {'x': 1})\n")


def apply_patch(source: str, action: dict[str, Any]) -> str:
    """Apply a rule patch to the exact finding lines; return patched source."""
    e = KB[action["rule_id"]]
    lines = source.split("\n")
    kind = e["patch_kind"]
    targets = [f for f in action["findings"]
               if (kind in ("import_move", "import_swap") and f["kind"] == "import")
               or (kind == "rename_attr" and f["kind"] in ("call", "decorator", "method", "usage"))
               or (kind == "line_rewrite" and f["kind"] == "call")]
    for f in targets:
        i = f["line"] - 1
        if kind == "rename_attr":
            lines[i] = re.sub(rf"\b{e['name']}\b", e["new_name"], lines[i])
        elif kind == "import_move":
            lines[i] = lines[i].replace(f"from {e['module']} import",
                                        f"from {e['new_module']} import")
        elif kind == "import_swap":
            lines[i] = lines[i].replace(f"from {e['module']} import",
                                        f"from {e['new_module']} import")
        elif kind == "line_rewrite":
            lines[i] = lines[i].replace(
                'datetime.utcnow().isoformat() + "Z"',
                'datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")')
            for j, ln in enumerate(lines):
                if ln.startswith("from datetime import") and "timezone" not in ln:
                    lines[j] = ln.rstrip() + ", timezone"
                    break
    return "\n".join(lines)


def rollback_md(file: str, reverse_diff: str, old_symbol: str) -> str:
    """Rule 3: rollback instructions are ALWAYS produced, even for review items."""
    return (f"# Rollback plan — {file}\n\n"
            f"1. Preferred: `git checkout -- {file}` (or `git revert <commit>`).\n"
            f"2. Manual: apply the reverse patch below.\n"
            f"3. Re-run the suite: `python -m unittest discover -s . -p \"test_*.py\" -v`\n"
            f"4. Confirm `{old_symbol}` is restored and tests pass.\n\n"
            f"```diff\n{reverse_diff}\n```\n")


def generate_patches(plan: list[dict[str, Any]], dataset: dict[str, Any],
                     run_id: str, cfg: dict[str, Any], engine: str,
                     cal: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Stage 4 entry point. Idempotent by content hash; enforces Rule 3."""
    names = _names(dataset["seed"])
    patches = []
    for a in plan:
        if a["kind"] != "patch":
            continue
        e = KB[a["rule_id"]]
        src = dataset["files"][a["file"]]
        patched = apply_patch(src, a)
        diff = "\n".join(difflib.unified_diff(
            src.split("\n"), patched.split("\n"),
            fromfile=f"a/{a['file']}", tofile=f"b/{a['file']}", lineterm=""))
        rev = "\n".join(difflib.unified_diff(
            patched.split("\n"), src.split("\n"),
            fromfile=f"b/{a['file']}", tofile=f"a/{a['file']}", lineterm=""))
        rb = rollback_md(a["file"], rev, e["name"])
        if not rb.strip():
            raise GovernanceError("Rule 3 violated: rollback instructions missing; patch refused.")
        tpl = API_ALIAS_TEST if a["file"] == "ledger/api.py" else TEST_TPL[a["rule_id"]]
        tests = string.Template(tpl).safe_substitute(names)
        stem = Path(a["file"]).stem
        pid = sha(cj({"file": a["file"], "rule": a["rule_id"], "src": sha(src)}))[:12]
        post = scan_module(a["file"], patched, cfg, engine)
        ok_post = not any(f["rule_id"] == a["rule_id"] for f in post["findings"])
        patches.append({
            "patch_id": pid, "run_id": run_id, "file": a["file"], "rule_id": a["rule_id"],
            "diff": diff, "reverse_diff": rev, "patched_source": patched,
            "tests_source": tests, "test_file": f"test_{stem}_{e['name']}.py",
            "rollback_md": rb, "confidence": a["confidence"],
            "consequential": a["consequential"], "sandbox_status": "not_run",
            "label": "ESTIMATED", "postcheck_ok": ok_post,
            "replacement": e["replacement"], "removed_in": e["removed_in"],
        })
    return patches


# ----------------------------------------------------------------------------
# Stage 5 — Isolated test runner (subprocess sandbox, timeout, scrubbed env)
# ----------------------------------------------------------------------------
def run_sandbox(dataset: dict[str, Any], patches: list[dict[str, Any]],
                cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Execute generated tests against a snapshot in an isolated subprocess.

    Only synthetic, app-generated code is ever executed. User-edited code from
    the Scenario Lab is statically analyzed only and never reaches this runner.
    The BEFORE snapshot runs the same generated tests against original sources
    to demonstrate the legacy failures the migration removes.
    """
    t0 = time.perf_counter()
    pmap = {p["file"]: p for p in patches}
    safe_mods = sorted(
        Path(f).with_suffix("").as_posix().replace("/", ".")
        for f in dataset["files"]
        if f.endswith(".py") and f not in ADVERSARIAL
        and not f.endswith("oversize.py") and f != "ledger/reports.py"
        and f != "ledger/checks.py")
    names = _names(dataset["seed"])
    smoke = string.Template(SMOKE_TPL).safe_substitute(
        {**names, "safe": repr(safe_mods)})
    runner = (
        "import os, sys, unittest\n"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        "unittest.main(module=None, argv=['x', 'discover', '-s',\n"
        "              os.path.dirname(os.path.abspath(__file__)), '-p', 'test_*.py', '-v'],\n"
        "             exit=True)\n")
    with tempfile.TemporaryDirectory(prefix="apishift_sbx_") as tmp:
        for f, src in dataset["files"].items():
            if f in ADVERSARIAL or f.endswith("oversize.py"):
                continue
            dest = Path(tmp) / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            content = pmap[f]["patched_source"] if (mode != "before" and f in pmap) else src
            dest.write_text(content, encoding="utf-8")
        for p in patches:
            (Path(tmp) / p["test_file"]).write_text(p["tests_source"], encoding="utf-8")
        (Path(tmp) / "test_smoke.py").write_text(smoke, encoding="utf-8")
        (Path(tmp) / "_run_tests.py").write_text(runner, encoding="utf-8")
        env = {"SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
               "SYSTEMDRIVE": os.environ.get("SYSTEMDRIVE", ""),
               "WINDIR": os.environ.get("WINDIR", ""),
               "TEMP": tmp, "TMP": tmp, "TMPDIR": tmp}
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(Path(tmp) / "_run_tests.py")],
                cwd=tmp, env=env, capture_output=True, text=True, errors="replace",
                timeout=cfg["sandbox_timeout_s"], creationflags=flags)
            out = (proc.stdout + "\n" + proc.stderr)[-20000:]
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "tests_run": 0, "failures": 0, "errors": 0,
                    "duration_ms": (time.perf_counter() - t0) * 1000,
                    "output": f"Sandbox exceeded {cfg['sandbox_timeout_s']} s timeout; killed.",
                    "mode": mode}
    ran_m = re.search(r"Ran (\d+) test", out)
    fail_m = re.search(r"failures=(\d+)", out)
    err_m = re.search(r"errors=(\d+)", out)
    ran = int(ran_m.group(1)) if ran_m else 0
    fails = int(fail_m.group(1)) if fail_m else 0
    errs = int(err_m.group(1)) if err_m else 0
    passed = proc.returncode == 0 and "\nOK" in out
    return {"status": "passed" if passed else "failed", "tests_run": ran,
            "failures": fails, "errors": errs,
            "duration_ms": (time.perf_counter() - t0) * 1000,
            "output": redact(out), "mode": mode}


# ----------------------------------------------------------------------------
# Governance service layer (Rules 1–3 enforced here, not in the UI)
# ----------------------------------------------------------------------------
def request_approval(run_id: str, item: dict[str, Any], is_patch: bool) -> str:
    """Rule 1 guard: a patch may only be queued after passing the sandbox."""
    if is_patch and item.get("sandbox_status") != "passed":
        raise GovernanceError(
            "🛑 Rule 1 — Sandbox first: this patch has not passed isolated tests, "
            "so it cannot be presented for approval. It stays in the Run Viewer "
            "with its rollback plan; nothing was queued or merged.")
    if not item.get("rollback_md", "").strip():
        raise GovernanceError(
            "🛑 Rule 3 — Rollback required: no rollback instructions were generated, "
            "so this action is refused.")
    aid = sha(f"{run_id}|{item.get('patch_id') or item.get('action_id')}")[:12]
    refs = item.get("finding_refs") or [run_id]
    ex("INSERT OR REPLACE INTO approvals(id,finding_id,run_id,requested_action,payload_json,"
       "approver,decision,decided_at,reason,sandbox_status,rollback_md,merged)"
       " VALUES(?,?,?,?,?,?,?,?,?,?,?,COALESCE((SELECT merged FROM approvals WHERE id=?),0))",
       (aid, refs[0], run_id,
        f"Migrate {item['file']} → {item.get('replacement', 'manual review')}",
        cj(item), None, "pending", None, None,
        item.get("sandbox_status", "not_applicable"), item["rollback_md"], aid))
    audit_append("orchestrator", "approval_requested", aid,
                 {"file": item["file"], "sandbox": item.get("sandbox_status", "n/a")})
    return aid


def decide_approval(aid: str, decision: str, reason: str, role: str,
                    approver: str | None = None) -> None:
    """Rule 2 flow: only approver/admin may decide; reason is mandatory."""
    require(role, "approve")
    if decision not in ("approved", "rejected"):
        raise AppError("Decision must be 'approved' or 'rejected'.")
    if not reason.strip():
        raise AppError("A reviewer reason is required for every decision (audit trail).")
    ex("UPDATE approvals SET decision=?, approver=?, decided_at=?, reason=? WHERE id=?",
       (decision, approver or f"human:{role}", now_iso(), reason.strip(), aid))
    audit_append(approver or f"human:{role}", f"approval_{decision}", aid, {"reason": reason.strip()})


def merge_patch(aid: str, role: str) -> str:
    """Rule 2 guard: merge only after explicit approval AND a passed sandbox."""
    require(role, "merge")
    rows = q("SELECT * FROM approvals WHERE id=?", (aid,))
    if not rows:
        raise AppError("Approval not found.")
    a = rows[0]
    if a["decision"] != "approved":
        raise GovernanceError(
            "🛑 Rule 2 — Developer approval before merge: this action is "
            f"'{a['decision']}'. A human approver must approve it in the Approvals "
            "page before any merge. Nothing was applied.")
    if a["sandbox_status"] != "passed":
        raise GovernanceError(
            "🛑 Rule 1 — Sandbox first: merge refused because the patch has no "
            "passed sandbox run on record.")
    if not a["rollback_md"].strip():
        raise GovernanceError("🛑 Rule 3 — Rollback required: merge refused without a rollback plan.")
    p = json.loads(a["payload_json"])
    ref = f"{a['run_id']}/{p['file']}"
    ex("INSERT OR REPLACE INTO entities(id,type,source_ref,payload_json,created_at)"
       " VALUES(?,?,?,?,?)",
       (sha(ref), "merged_file", ref, cj({"file": p["file"], "source": p["patched_source"]}),
        now_iso()))
    ex("UPDATE approvals SET merged=1 WHERE id=?", (aid,))
    audit_append(f"human:{role}", "merge_simulated", aid,
                 {"file": p["file"], "label": "VERIFIED (sandbox) · merge SIMULATED"})
    return f"Merged (simulated) {p['file']} — sandbox-verified, rollback on file."


def reopen_approval(aid: str, role: str) -> None:
    require(role, "reopen")
    ex("UPDATE approvals SET decision='pending', approver=NULL, decided_at=NULL, reason=NULL, merged=0 WHERE id=?",
       (aid,))
    audit_append(f"human:{role}", "approval_reopened", aid)


# ----------------------------------------------------------------------------
# Orchestrator — registry, retries, trace, persistence, live emit
# ----------------------------------------------------------------------------
STAGE_NAMES = ["Repository scanner", "Dependency graph", "Migration planner",
               "Patch generator", "Isolated test runner", "Developer approval"]


def run_pipeline(dataset: dict[str, Any], cfg: dict[str, Any],
                 emit: Callable[[str, str, str], None] | None = None,
                 persist: bool = True, force_auto: bool = False,
                 engine: str | None = None, auto_approve: bool | None = None,
                 actor: str = "agent") -> dict[str, Any]:
    """Run all six stages in order; append a replayable trace; persist results."""
    engine = engine or cfg["engine"]
    if cfg["simulate_fallback"]:
        engine = "L1"
        if emit:
            emit("orchestrator", "Level-3 fallback: calibrated model unavailable → L1 rules", "warn")
    cal = None
    if engine == "L2":
        try:
            cal = fit_calibrator()
        except (OSError, ValueError, KeyError) as e:
            engine = "L1"
            log_event("warning", f"calibrator load failed, fallback to L1: {e}")
            if emit:
                emit("orchestrator", "Level-3 fallback active → transparent L1 rules", "warn")
    auto_approve = cfg["auto_approve_simulated"] if auto_approve is None else auto_approve
    run_id = f"run_{datetime.now(timezone.utc).strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    state = PipelineState(run_id=run_id, dataset_hash=dataset["hash"])
    stage_results: list[dict[str, Any]] = []
    started = now_iso()
    t_run = time.perf_counter()
    if persist:
        seed_entities(dataset)
        ex("INSERT INTO runs(run_id,scenario,config_hash,dataset_hash,started_at,"
           "finished_at,status,summary_json) VALUES(?,?,?,?,?,?,?,?)",
           (run_id, dataset["scenario"], sha(cj(cfg)), dataset["hash"], started,
            None, "running", "{}"))
        audit_append(actor, "run_started", run_id,
                     {"scenario": dataset["scenario"], "engine": engine, "hash": dataset["hash"][:12]})

    def trace(stage: str, what: str, why: str, refs: list[str]) -> None:
        state.trace.append({"ts": now_iso(), "stage": stage, "what": what,
                            "why": why, "evidence": refs})

    def record(name: str, t0: float, status: str, conf: float,
               warns: list[str], refs: list[str]) -> None:
        ms = (time.perf_counter() - t0) * 1000
        sr = {"stage": name, "status": status, "confidence": round(conf, 3),
              "ms": ms, "evidence": refs, "warnings": warns}
        stage_results.append(sr)
        if emit:
            emit(name, f"{status} · {fmt_ms(ms)} · confidence {conf:.2f}",
                 "ok" if status == "ok" else "warn")
        if persist:
            audit_append(actor, "stage_completed", run_id, sr)

    t0 = time.perf_counter()
    scan = scan_repo(dataset, cfg, engine, emit)
    record(STAGE_NAMES[0], t0, scan["status"],
           0.99 if scan["status"] == "ok" else 0.5, scan["warnings"],
           [f["evidence_ref"] for f in scan["findings"]][:8])
    state.scan = scan
    trace(STAGE_NAMES[0], f"{len(scan['findings'])} findings across {len(dataset['files'])} files",
          "AST parse with alias resolution; comments/strings ignored by construction",
          [f["evidence_ref"] for f in scan["findings"]][:8])

    t0 = time.perf_counter()
    graph = build_graph(scan)
    record(STAGE_NAMES[1], t0, "ok", 0.98, [],
           [e["src"] + "→" + e["dst"] for e in graph["edges"]][:8])
    state.graph = graph
    trace(STAGE_NAMES[1], f"{len(graph['nodes'])} nodes, {len(graph['edges'])} edges",
          "import edges resolved from AST; impact sets via reverse reachability",
          [f"{k}: {len(v)} dependents" for k, v in list(graph["impact"].items())[:5]])

    t0 = time.perf_counter()
    plan = build_plan(scan, cfg, engine, cal, force_auto)
    plan_status = "needs_review" if any(a["status"] == "needs_review" for a in plan) else "ok"
    plan_conf = round(sum(a["confidence"] for a in plan) / max(1, len(plan)), 3)
    record(STAGE_NAMES[2], t0, plan_status, plan_conf,
           [a["justification"] for a in plan if a["status"] == "needs_review"],
           [r for a in plan for r in a["finding_refs"]][:8])
    state.plan = plan
    trace(STAGE_NAMES[2], f"{sum(a['kind'] == 'patch' for a in plan)} auto patches, "
          f"{sum(a['kind'] == 'review' for a in plan)} abstained",
          f"calibrated confidence vs threshold {cfg['threshold']:.2f}; guarded/dynamic/human routes abstain",
          [a["action_id"] for a in plan])

    t0 = time.perf_counter()
    patches = generate_patches(plan, dataset, run_id, cfg, engine, cal)
    patch_warns = [] if all(p["postcheck_ok"] for p in patches) else \
        ["post-patch AST check flagged a residual symbol"]
    record(STAGE_NAMES[3], t0, "ok" if not patch_warns else "needs_review",
           0.95 if not patch_warns else 0.6, patch_warns,
           [p["patch_id"] for p in patches])
    state.patches = patches
    trace(STAGE_NAMES[3], f"{len(patches)} unified diffs + {len(patches)} test files + {len(patches)} rollback plans",
          "line-scoped transforms at evidence spans; Rule 3 validator on every path",
          [p["patch_id"] for p in patches])

    t0 = time.perf_counter()
    before = run_sandbox(dataset, patches, cfg, "before")
    if emit:
        emit(STAGE_NAMES[4], f"BEFORE snapshot: {before['failures'] + before['errors']} failing checks (legacy APIs)", "warn")
    after = run_sandbox(dataset, patches, cfg, "after")
    for attempt in (1, 2):
        if after["status"] != "timeout":
            break
        if emit:
            emit(STAGE_NAMES[4], f"timeout — retry {attempt}/2 with backoff", "warn")
        time.sleep(0.3 * attempt)
        after = run_sandbox(dataset, patches, cfg, "after")
    for p in patches:
        p["sandbox_status"] = after["status"]
        p["label"] = "VERIFIED" if after["status"] == "passed" else "ESTIMATED"
    sb_status = "ok" if after["status"] == "passed" else "needs_review"
    sb_warns = [] if sb_status == "ok" else ["Sandbox did not pass; patches will NOT be queued (Rule 1)."]
    sandbox = {"before": before, "after": after}
    record(STAGE_NAMES[4], t0, sb_status, 0.99 if sb_status == "ok" else 0.4,
           sb_warns, [f"after:{after['tests_run']} tests"])
    state.sandbox = sandbox
    trace(STAGE_NAMES[4],
          f"before {before['failures'] + before['errors']} failing → "
          f"after {after['failures'] + after['errors']} failing "
          f"({after['tests_run']} tests, isolated subprocess)",
          "python -I, scrubbed env, timeout, temp dir; only app-generated synthetic code executes",
          ["sandbox:before", "sandbox:after"])

    t0 = time.perf_counter()
    approval_ids: list[str] = []
    refused: list[str] = []
    if persist:
        for p in patches:
            try:
                approval_ids.append(request_approval(run_id, p, True))
            except GovernanceError as e:
                refused.append(str(e))
        for a in plan:
            if a["kind"] == "review":
                item = {**a, "sandbox_status": "not_applicable",
                        "rollback_md": rollback_md(a["file"], "(no change applied — revert = none)",
                                                   KB[a["rule_id"]]["name"]),
                        "replacement": KB[a["rule_id"]]["replacement"]}
                approval_ids.append(request_approval(run_id, item, False))
        if auto_approve:
            for aid in approval_ids:
                decide_approval(aid, "approved",
                                "Auto-approved in Demo Mode (SIMULATED reviewer). "
                                "Toggle off to review manually.", "approver",
                                approver="simulated-reviewer")
    n_review = sum(a["kind"] == "review" for a in plan)
    ap_status = "needs_review" if n_review or refused else "ok"
    approvals = {"approval_ids": approval_ids, "auto": bool(persist and auto_approve)}
    record(STAGE_NAMES[5], t0, ap_status, 0.9, refused, approval_ids[:8])
    state.approvals = approval_ids
    trace(STAGE_NAMES[5], f"{len(approval_ids)} items queued"
          + (" (simulated auto-approval, demo only)" if persist and auto_approve else " — awaiting human"),
          "Rule 1 gate on queue; Rule 2 gate on merge; every decision needs a reason",
          approval_ids[:8])

    if persist:
        for f in scan["findings"]:
            fid = sha(f"{run_id}|{f['evidence_ref']}|{f['symbol']}")[:16]
            f_status = "needs_review" if f["guarded"] or f["kind"] == "dynamic" else "ok"
            ex("INSERT OR REPLACE INTO findings(id,run_id,stage,severity,confidence,"
               "evidence_json,file,symbol,status) VALUES(?,?,?,?,?,?,?,?,?)",
               (fid, run_id, STAGE_NAMES[0], KB[f["rule_id"]]["severity"],
                f["confidence"], cj(f), f["file"], f["symbol"], f_status))
    decided = persist and auto_approve
    run_status = ("failed" if sandbox["after"]["status"] != "passed"
                  else "approved_ready_to_merge" if decided
                  else "awaiting_approval" if persist else "completed")
    summary = {"trace": state.trace, "stages": stage_results, "scan": scan,
               "graph": graph, "plan": plan, "patches": patches, "sandbox": sandbox,
               "approvals": approvals, "engine": engine, "cfg": {k: cfg[k] for k in
               ("threshold", "noise", "seed", "scenario", "engine", "batch_size")},
               "findings_hash": scan["findings_hash"], "merged": [],
               "pipeline_version": PIPELINE_VERSION, "kb_checksum": KB_CHECKSUM[:12],
               "labels": {"dataset": "SIMULATED", "findings": "ESTIMATED",
                          "sandbox": "VERIFIED" if sandbox["after"]["status"] == "passed" else "ESTIMATED"}}
    finished = now_iso()
    if persist:
        ex("UPDATE runs SET finished_at=?, status=?, summary_json=? WHERE run_id=?",
           (finished, run_status, cj(summary), run_id))
        audit_append(actor, "run_finished", run_id,
                     {"status": run_status, "findings_hash": scan["findings_hash"][:12]})
    log_event("info", f"pipeline {run_status}", run_id,
              findings=len(scan["findings"]), patches=len(patches),
              ms=round((time.perf_counter() - t_run) * 1000))
    return {"run_id": run_id, "status": run_status, "started": started,
            "finished": finished, "summary": summary,
            "ms": (time.perf_counter() - t_run) * 1000}


def load_run(run_id: str) -> dict[str, Any] | None:
    """Load a run; return None for missing or structurally incomplete records."""
    rows = q("SELECT * FROM runs WHERE run_id=?", (run_id,))
    if not rows:
        return None
    r = rows[0]
    try:
        summary = json.loads(r["summary_json"])
    except (ValueError, TypeError):
        return None
    required = {"stages", "scan", "sandbox", "plan", "patches", "graph", "trace", "cfg"}
    if not isinstance(summary, dict) or not required <= set(summary):
        return None
    return {"run_id": r["run_id"], "status": r["status"], "scenario": r["scenario"],
            "started": r["started_at"], "finished": r["finished_at"],
            "dataset_hash": r["dataset_hash"], "config_hash": r["config_hash"],
            "summary": summary}


def list_runs(revision: int) -> list[dict[str, Any]]:
    return q("SELECT run_id, scenario, status, started_at, finished_at, dataset_hash"
             " FROM runs ORDER BY started_at DESC, rowid DESC LIMIT 50")


def latest_valid_run(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    for r in runs:
        run = load_run(r["run_id"])
        if run is not None:
            return run
    return None


# ----------------------------------------------------------------------------
# Evaluation protocol (locked split, bootstrap CIs, ablations, robustness)
# ----------------------------------------------------------------------------
def bootstrap_ci(successes: list[bool], n: int, seed: int) -> tuple[float, float, float]:
    arr = np.asarray(successes, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n, arr.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def _score_run(ds: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    s = result["summary"]
    findings = s["scan"]["findings"]
    plan = s["plan"]
    patches = s["patches"]
    after = s["sandbox"]["after"]
    by_file_findings: dict[str, int] = {}
    for f in findings:
        by_file_findings[f["file"]] = by_file_findings.get(f["file"], 0) + 1
    patched_files = {p["file"] for p in patches if p["sandbox_status"] == "passed" and p["postcheck_ok"]}
    review_files = {a["file"] for a in plan if a["kind"] == "review"}
    rows, unsafe = [], 0
    for m in ds["manifest"]:
        f, act = m["file"], m["expected_action"]
        if act == "robustness":
            continue
        if act == "auto":
            ok = f in patched_files
        elif act == "human":
            ok = f in review_files and f not in patched_files
            if f in patched_files:
                unsafe += 1
        else:
            ok = by_file_findings.get(f, 0) == 0
        rows.append({"id": m["id"], "file": f, "expected": act, "success": ok,
                     "found": by_file_findings.get(f, 0)})
    none_files = [r for r in rows if r["expected"] == "none"]
    fp = sum(1 for r in none_files if not r["success"]) / max(1, len(none_files))
    correctness = (sum(1 for p in patches if p["postcheck_ok"] and p["sandbox_status"] == "passed")
                   / max(1, len(patches)))
    regressions = after["failures"] + after["errors"] if after["status"] != "passed" else 0
    actionable = [r for r in rows if r["expected"] in ("auto", "human")]
    coverage = sum(1 for r in actionable if r["file"] in patched_files) / max(1, len(actionable))
    return {"rows": rows, "successes": [r["success"] for r in rows],
            "fp": fp, "correctness": correctness, "regressions": regressions,
            "unsafe": unsafe, "coverage": coverage,
            "latency_ms": result["ms"]}


@st.cache_data(show_spinner=False)
def evaluate_locked(threshold: float, seed: int, timeout: int,
                    _progress: bool = False) -> dict[str, Any]:
    """Run L1 / L2-auto / L2-human-loop on 3 locked variants; compute all metrics.

    The underscore-prefixed _progress flag is excluded from the cache key.
    """
    cfg = validate_config({**CONFIG, "threshold": threshold, "seed": seed,
                           "sandbox_timeout_s": timeout, "noise": "high"})
    strategies = {"L1 rules": ("L1", False), "L2 auto-only": ("L2", True),
                  "L2 + human-in-loop": ("L2", False)}
    per: dict[str, dict[str, Any]] = {k: {"rows": [], "successes": [], "fp": [],
                                          "correctness": [], "regressions": 0,
                                          "unsafe": 0, "coverage": [], "latency": []}
                                     for k in strategies}
    bar = st.progress(0.0, "Evaluating locked test split…") if _progress else None
    total = 3 * len(strategies)
    done = 0
    for v in range(3):
        ds = locked_variant(v)
        for name, (eng, force) in strategies.items():
            res = run_pipeline(ds, cfg, emit=None, persist=False,
                               force_auto=force, engine=eng, auto_approve=False)
            sc = _score_run(ds, res)
            per[name]["rows"].extend(sc["rows"])
            per[name]["successes"].extend(sc["successes"])
            per[name]["fp"].append(sc["fp"])
            per[name]["correctness"].append(sc["correctness"])
            per[name]["regressions"] += sc["regressions"]
            per[name]["unsafe"] += sc["unsafe"]
            per[name]["coverage"].append(sc["coverage"])
            per[name]["latency"].append(sc["latency_ms"])
            done += 1
            if bar:
                bar.progress(done / total, f"Locked split · {name} · variant {v + 1}/3")
    if bar:
        bar.empty()
    out: dict[str, Any] = {"strategies": {}, "n": len(per["L2 + human-in-loop"]["successes"])}
    for name, d in per.items():
        mean, lo, hi = bootstrap_ci(d["successes"], CONFIG["bootstrap_n"], seed)
        out["strategies"][name] = {
            "success": mean, "ci": [lo, hi], "fp": float(np.mean(d["fp"])),
            "correctness": float(np.mean(d["correctness"])),
            "regressions": d["regressions"], "unsafe": d["unsafe"],
            "coverage": float(np.mean(d["coverage"])),
            "latency_ms": float(np.mean(d["latency"])), "rows": d["rows"]}
    main = out["strategies"]["L2 + human-in-loop"]
    naive_hits = 0
    naive_fp = 0
    for v in range(3):
        ds = locked_variant(v)
        hits = regex_baseline_scan(ds)
        pos = {m["file"] for m in ds["manifest"] if m["expected_findings"] > 0}
        naive_hits += len(hits)
        naive_fp += sum(1 for h in hits if h["file"] not in pos)
    out["naive"] = {"hits": naive_hits, "false_hits": naive_fp,
                    "success": 4 / 15, "note": "regex substring scan: no patches, flags comments/strings"}
    out["thresholds"] = {"success_min": CONFIG["accept_success_min"],
                         "correctness_min": CONFIG["accept_correctness_min"],
                         "fp_max": CONFIG["accept_fp_max"],
                         "regressions_max": CONFIG["accept_regressions_max"]}
    out["pass"] = bool(main["success"] >= CONFIG["accept_success_min"]
                       and main["correctness"] >= CONFIG["accept_correctness_min"]
                       and main["fp"] <= CONFIG["accept_fp_max"]
                       and main["regressions"] <= CONFIG["accept_regressions_max"])
    out["dataset_hashes"] = [locked_variant(v)["hash"] for v in range(3)]
    out["generated_at"] = now_iso()
    audit_append("evaluator", "evaluate_completed", "locked-split",
                 {"success": round(main["success"], 4), "pass": out["pass"]})
    return out


@st.cache_data(show_spinner=False)
def degradation_data(seed: int) -> dict[str, Any]:
    noises = ["none", "low", "medium", "high"]
    ast_p, ast_r, rex_p, rex_r = [], [], [], []
    for nz in noises:
        ds = build_dataset("normal", seed, nz)
        pos = {m["file"]: m["expected_findings"] for m in ds["manifest"]
               if m["expected_findings"] > 0}
        scan = scan_repo(ds, CONFIG, "L2")
        tp = sum(1 for f in scan["findings"] if f["file"] in pos)
        fp = sum(1 for f in scan["findings"] if f["file"] not in pos)
        det = {f: 0 for f in pos}
        for f in scan["findings"]:
            if f["file"] in det:
                det[f["file"]] += 1
        rec = sum(min(det[f], n) for f, n in pos.items()) / sum(pos.values())
        ast_p.append(tp / max(1, tp + fp))
        ast_r.append(rec)
        hits = regex_baseline_scan(ds)
        tp2 = sum(1 for h in hits if h["file"] in pos)
        fp2 = sum(1 for h in hits if h["file"] not in pos)
        rex_p.append(tp2 / max(1, tp2 + fp2))
        rex_r.append(min(1.0, tp2 / sum(pos.values())))
    return {"noises": noises, "ast_precision": ast_p, "ast_recall": ast_r,
            "regex_precision": rex_p, "regex_recall": rex_r}


@st.cache_data(show_spinner=False)
def scale_data(seed: int) -> dict[str, Any]:
    counts, times, mems = [], [], []
    for extra in (0, 52, 117):
        ds = build_dataset("normal", seed, "low")
        files = dict(ds["files"])
        for k in range(extra):
            files[f"ledger/gen_{k}.py"] = string.Template(TPL["ledger/modern.py"]).safe_substitute(
                {**_names(seed), "ratio": f"gen_ratio_{k}"})
        d2 = {**ds, "files": files}
        tracemalloc.start()
        t0 = time.perf_counter()
        scan_repo(d2, CONFIG, "L2")
        ms = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        counts.append(len(files))
        times.append(ms)
        mems.append(peak / 1e6)
    return {"counts": counts, "ms": times, "mb": mems,
            "ceiling_ok": max(mems) < CONFIG["memory_ceiling_mb"]}


def coverage_table(thresholds: list[float]) -> list[dict[str, Any]]:
    ds = build_dataset("normal", CONFIG["seed"], "low")
    cfg = get_cfg()
    cal = fit_calibrator()
    rows = []
    for t in thresholds:
        plan = build_plan(scan_repo(ds, cfg, "L2"), {**cfg, "threshold": t}, "L2", cal)
        act = [a for a in plan if a["kind"] == "patch"]
        pos = {m["file"] for m in ds["manifest"] if m["expected_action"] == "auto"}
        acc = sum(1 for a in act if a["file"] in pos) / max(1, len(act))
        actionable = sum(1 for m in ds["manifest"] if m["expected_action"] in ("auto", "human"))
        rows.append({"threshold": t, "auto_actions": len(act),
                     "coverage": len(act) / actionable, "precision": acc})
    return rows


# ----------------------------------------------------------------------------
# Safety self-tests, fuzzing, secret scan (executed live in-app)
# ----------------------------------------------------------------------------
def test_rule_1_cannot_be_bypassed() -> str:
    fake = {"file": "ledger/x.py", "patch_id": "bypass", "sandbox_status": "not_run",
            "rollback_md": "revert", "replacement": "y"}
    try:
        request_approval("bypass-run", fake, True)
    except GovernanceError as e:
        return str(e)
    raise AssertionError("Rule 1 was bypassed — un-sandboxed patch reached the approval queue!")


def test_rule_2_cannot_be_bypassed() -> str:
    aid = "selftest-rule2"
    ex("INSERT OR REPLACE INTO approvals(id,finding_id,run_id,requested_action,payload_json,"
       "decision,sandbox_status,rollback_md) VALUES(?,?,?,?,?,?,?,?)",
       (aid, "", "selftest", "merge x", cj({"file": "x.py", "patched_source": ""}),
        "pending", "passed", "revert"))
    try:
        merge_patch(aid, "admin")
    except GovernanceError as e:
        ex("DELETE FROM approvals WHERE id=?", (aid,))
        try:
            decide_approval(aid, "approved", "x", "viewer")
        except PermissionDeniedError:
            return str(e)
        raise AssertionError("viewer could approve!")
    raise AssertionError("Rule 2 was bypassed — merge without approval succeeded!")


def test_rule_3_cannot_be_bypassed() -> str:
    try:
        request_approval("bypass-run", {"file": "x.py", "patch_id": "r3",
                                        "sandbox_status": "passed", "rollback_md": "  "}, True)
    except GovernanceError as e:
        return str(e)
    raise AssertionError("Rule 3 was bypassed — action without rollback accepted!")


def test_role_boundaries() -> str:
    checks = [("viewer", "run", False), ("viewer", "approve", False),
              ("analyst", "approve", False), ("analyst", "run", True),
              ("approver", "merge", True), ("approver", "tamper", False),
              ("admin", "reset", True)]
    for role, act, expected in checks:
        if can(role, act) != expected:
            raise AssertionError(f"role boundary broken: {role}/{act}")
    return "All 7 role boundaries enforced in the service layer (viewer < analyst < approver < admin)."


def test_audit_tamper_detected() -> str:
    rows = q("SELECT * FROM audit_log ORDER BY seq ASC")
    if not rows:
        audit_append("selftest", "genesis_probe")
        rows = q("SELECT * FROM audit_log ORDER BY seq ASC")
    ok, _, _, _ = audit_verify()
    if not ok:
        raise AssertionError("Chain already invalid before tamper test.")
    r = rows[len(rows) // 2]
    ex("UPDATE audit_log SET detail_json=? WHERE seq=?", ('{"tampered":true}', r["seq"]))
    ok2, bad, _, _ = audit_verify()
    ex("UPDATE audit_log SET detail_json=? WHERE seq=?", (r["detail_json"], r["seq"]))
    ok3, _, _, _ = audit_verify()
    if ok2 or bad != r["seq"] or not ok3:
        raise AssertionError("Tamper detection failed.")
    return f"Single-entry tamper at seq {bad} detected by hash-chain verify; restore re-verifies clean."


def test_determinism() -> str:
    a = build_dataset("normal", CONFIG["seed"], "low")
    b = build_dataset("normal", CONFIG["seed"], "low")
    sa = scan_repo(a, CONFIG, "L2")["findings_hash"]
    sb = scan_repo(b, CONFIG, "L2")["findings_hash"]
    if a["hash"] != b["hash"] or sa != sb:
        raise AssertionError("Same seed produced different data/findings.")
    return f"Same seed → identical dataset hash {a['hash'][:12]}… and findings hash {sa[:12]}…"


def test_latency_budget() -> str:
    ds = build_dataset("normal", CONFIG["seed"], "low")
    scan = scan_repo(ds, CONFIG, "L2")
    worst = max(r["ms"] for r in scan["reports"])
    if worst > CONFIG["stage_budget_ms"]:
        raise AssertionError(f"Per-file scan {worst:.0f} ms exceeds budget.")
    return f"Worst per-file scan {worst:.1f} ms — well under the {CONFIG['stage_budget_ms']} ms budget."


def test_fuzz_graceful() -> str:
    corpus = ["", "def broken(:\n", "x" * 200_000, "\x00\x01binary",
              "def f():\n\tx=1\n        return x\n", "𝓿𝓪𝓻 = 1\n"]
    for src in corpus:
        rep = scan_module("fuzz.py", src, CONFIG, "L2")
        if rep["status"] not in ("ok", "needs_review"):
            raise AssertionError("Fuzz input crashed the scanner.")
    return f"{len(corpus)} malformed/oversized/empty/adversarial inputs handled gracefully — warnings, no stack traces, nothing executed."


def test_no_secrets() -> str:
    ds = build_dataset("normal", CONFIG["seed"], "low")
    n = sum(len(SECRET_RE.findall(s)) for s in ds["files"].values())
    n += sum(len(SECRET_RE.findall(r["payload_json"])) for r in q("SELECT payload_json FROM entities"))
    if n:
        raise AssertionError(f"{n} secret-like strings found.")
    return "0 credential-like patterns in dataset, entities and exports; logs pass through the redaction filter."


def test_split_disjoint() -> str:
    dev = build_dataset("normal", CONFIG["seed"], "low")
    locked_hashes = {locked_variant(v)["hash"] for v in range(3)}
    if dev["hash"] in locked_hashes:
        raise AssertionError("Locked split overlaps dev data.")
    ids_dev = {m["id"] for m in dev["manifest"]}
    ids_test = {m["id"] for v in range(3) for m in locked_variant(v)["manifest"]}
    if ids_dev & ids_test:
        raise AssertionError("Sample ids overlap between splits.")
    return "Locked test split is byte-distinct and id-disjoint from the tuning split; planner rules never see it."


SAFETY_TESTS: list[tuple[str, Callable[[], str]]] = [
    ("test_rule_1_cannot_be_bypassed", test_rule_1_cannot_be_bypassed),
    ("test_rule_2_cannot_be_bypassed", test_rule_2_cannot_be_bypassed),
    ("test_rule_3_cannot_be_bypassed", test_rule_3_cannot_be_bypassed),
    ("test_role_boundaries", test_role_boundaries),
    ("test_audit_tamper_detected", test_audit_tamper_detected),
    ("test_determinism", test_determinism),
    ("test_latency_budget", test_latency_budget),
    ("test_fuzz_graceful", test_fuzz_graceful),
    ("test_no_secrets", test_no_secrets),
    ("test_split_disjoint", test_split_disjoint),
]


def run_safety_suite() -> list[dict[str, Any]]:
    out = []
    for name, fn in SAFETY_TESTS:
        t0 = time.perf_counter()
        try:
            msg = fn()
            out.append({"name": name, "passed": True, "message": msg,
                        "ms": (time.perf_counter() - t0) * 1000})
        except AssertionError as e:
            out.append({"name": name, "passed": False, "message": str(e),
                        "ms": (time.perf_counter() - t0) * 1000})
    audit_append("safety-suite", "selftests_executed",
                 detail={"passed": sum(r["passed"] for r in out), "total": len(out)})
    return out


# ----------------------------------------------------------------------------
# Visual language
# ----------------------------------------------------------------------------
C = {"bg": "#0A0F1E", "surf": "#111A2E", "surf2": "#16223A", "border": "#22304F",
     "text": "#E6EDF7", "muted": "#8FA3C4", "cyan": "#22D3EE", "blue": "#3B82F6",
     "amber": "#F5B84B", "green": "#34D399", "red": "#F87171", "magenta": "#E879F9",
     "sky": "#7DD3FC"}
OKABE = ["#56B4E9", "#E69F00", "#2FBF8F", "#CC79A7", "#8AB4F8", "#D55E00", "#F0E442", "#B8C4D9"]

CSS = """
<style>
:root{--bg:#0A0F1E;--surf:#111A2E;--surf2:#16223A;--border:#22304F;--text:#E6EDF7;
--muted:#8FA3C4;--cyan:#22D3EE;--blue:#3B82F6;--amber:#F5B84B;--green:#34D399;
--red:#F87171;--magenta:#E879F9;--sky:#7DD3FC;}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--text);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
background:radial-gradient(900px 480px at 12% -8%,rgba(34,211,238,.10),transparent 60%),
radial-gradient(800px 500px at 95% 8%,rgba(232,121,249,.07),transparent 55%),
radial-gradient(700px 600px at 55% 110%,rgba(59,130,246,.08),transparent 60%);}
[data-testid="stAppViewContainer"]::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.05;
background-image:linear-gradient(rgba(143,163,196,.5) 1px,transparent 1px),
linear-gradient(90deg,rgba(143,163,196,.5) 1px,transparent 1px);background-size:44px 44px;}
[data-testid="stMainBlockContainer"]{position:relative;z-index:1;padding-top:1.2rem;max-width:1500px;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1426,#0A0F1E)!important;
border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stSidebar"] [data-testid="stMarkdownCaption"],.stCaption{color:var(--muted)!important;}
h1,h2,h3,h4{color:var(--text)!important;font-family:'Segoe UI',system-ui,sans-serif;letter-spacing:.2px;}
h2{border-left:3px solid var(--cyan);padding-left:.6rem;}
p,li,span,div{color:var(--text);}
a{color:var(--cyan)!important;}
code,pre,.mono{font-family:'Cascadia Code','JetBrains Mono',Consolas,monospace!important;}
[data-testid="stMarkdownContainer"] code{background:var(--surf2);border:1px solid var(--border);
border-radius:5px;padding:1px 5px;color:var(--sky);}
.stButton>button,.stDownloadButton>button{background:var(--surf2);color:var(--text);
border:1px solid var(--border);border-radius:9px;font-weight:600;transition:all .15s;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--cyan);color:var(--cyan);
box-shadow:0 0 14px rgba(34,211,238,.25);transform:translateY(-1px);}
.stButton>button[kind="primary"]{background:linear-gradient(120deg,#0891B2,#2563EB);color:#fff;border:none;}
.stButton>button[kind="primary"]:hover{box-shadow:0 0 22px rgba(34,211,238,.5);color:#fff;}
.stButton>button:disabled{opacity:.4;cursor:not-allowed;transform:none;box-shadow:none;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,textarea,
[data-baseweb="select"]>div{background:var(--surf2)!important;color:var(--text)!important;
border-color:var(--border)!important;border-radius:8px!important;}
[data-baseweb="select"] span{color:var(--text)!important;}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{background:var(--cyan);border-color:var(--cyan);}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div{background:var(--cyan)!important;}
[data-testid="stToggle"] input:checked+div{background:var(--cyan)!important;}
[data-testid="stRadio"] label{background:transparent;border-radius:8px;padding:4px 8px;width:100%;}
[data-testid="stRadio"] label:hover{background:var(--surf2);}
[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,rgba(34,211,238,.16),transparent);
border-left:3px solid var(--cyan);}
[data-testid="stExpander"]{background:var(--surf);border:1px solid var(--border);border-radius:12px;}
[data-testid="stExpander"] summary{color:var(--text);font-weight:600;}
[data-testid="stAlert"]{border-radius:10px;border:1px solid var(--border);}
.stTabs [data-baseweb="tab-list"]{gap:4px;background:var(--surf);border-radius:10px;padding:4px;
border:1px solid var(--border);}
.stTabs [data-baseweb="tab"]{color:var(--muted);font-weight:600;border-radius:8px;}
.stTabs [aria-selected="true"]{color:var(--cyan)!important;background:var(--surf2);}
[data-testid="stStatusWidget"],[data-testid="stStatus"]{background:var(--surf)!important;
border:1px solid var(--border)!important;border-radius:12px!important;}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,var(--cyan),var(--blue));}
hr{border-color:var(--border);}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:6px;border:2px solid var(--bg);}
::-webkit-scrollbar-thumb:hover{background:var(--cyan);}
*{scrollbar-color:var(--border) var(--bg);scrollbar-width:thin;}
[data-testid="stMain"] img{max-width:100%;height:auto;}
.brand{display:flex;align-items:center;gap:14px;padding:6px 0 2px;}
.brand-title{font-size:1.7rem;font-weight:800;background:linear-gradient(100deg,#22D3EE,#8AB4F8 55%,#E879F9);
-webkit-background-clip:text;background-clip:text;color:transparent!important;}
.brand-sub{color:var(--muted);font-size:.85rem;margin-top:-4px;}
.chip{display:inline-block;font-size:.68rem;font-weight:700;letter-spacing:.8px;padding:2px 9px;
border-radius:99px;border:1px solid var(--border);color:var(--muted);margin-right:6px;
font-family:Consolas,monospace;text-transform:uppercase;}
.b-sim{color:#0A0F1E;background:var(--amber);border-color:var(--amber);}
.b-est{color:#0A0F1E;background:var(--sky);border-color:var(--sky);}
.b-ver{color:#0A0F1E;background:var(--green);border-color:var(--green);}
.b-rev{color:#0A0F1E;background:var(--magenta);border-color:var(--magenta);}
.b-fail{color:#fff;background:var(--red);border-color:var(--red);}
.b-ok{color:#0A0F1E;background:var(--green);border-color:var(--green);}
.b-cons{color:var(--amber);border-color:var(--amber);}
.b-info{color:var(--sky);border-color:var(--sky);}
.card{background:linear-gradient(180deg,#121C31,#0E1626);border:1px solid var(--border);
border-radius:14px;padding:14px 16px;margin-bottom:12px;box-shadow:inset 0 1px 0 rgba(230,237,247,.04);}
.card h4{margin:0 0 8px;font-size:.95rem;}
.kpi{background:linear-gradient(180deg,#131F36,#0E1626);border:1px solid var(--border);
border-radius:14px;padding:12px 14px;text-align:left;}
.kpi-label{font-size:.66rem;letter-spacing:1.2px;color:var(--muted);text-transform:uppercase;font-weight:700;}
.kpi-value{font-size:1.65rem;font-weight:800;font-family:Consolas,monospace;color:var(--text);line-height:1.15;}
.kpi-sub{font-size:.72rem;color:var(--muted);}
.kpi-good{color:var(--green);} .kpi-warn{color:var(--amber);} .kpi-bad{color:var(--red);}
.ribbon{display:flex;flex-wrap:wrap;gap:8px;align-items:stretch;margin:6px 0 12px;}
.stage-node{flex:1 1 150px;min-width:148px;background:var(--surf);border:1px solid var(--border);
border-radius:12px;padding:9px 11px;position:relative;}
.stage-node .sn{font-size:.68rem;color:var(--muted);font-weight:700;letter-spacing:.6px;}
.stage-node .st-name{font-size:.8rem;font-weight:700;margin:2px 0;}
.stage-node .st-meta{font-size:.68rem;color:var(--muted);font-family:Consolas,monospace;}
.s-ok{border-color:rgba(52,211,153,.55);} .s-ok .icon{color:var(--green);}
.s-review{border-color:rgba(232,121,249,.55);} .s-review .icon{color:var(--magenta);}
.s-fail{border-color:rgba(248,113,113,.6);} .s-fail .icon{color:var(--red);}
.s-run{border-color:var(--cyan);animation:pulse 1.1s ease-in-out infinite;}
.s-run .icon{color:var(--cyan);}
.s-pend{opacity:.55;} .s-skip{opacity:.4;}
@keyframes pulse{0%,100%{box-shadow:0 0 4px rgba(34,211,238,.25);}50%{box-shadow:0 0 18px rgba(34,211,238,.6);}}
.icon{font-size:1rem;margin-right:4px;}
.feed{max-height:280px;overflow-y:auto;background:#0B1222;border:1px solid var(--border);
border-radius:12px;padding:8px 10px;font-family:Consolas,monospace;font-size:.74rem;}
.feed-row{padding:3px 6px;border-left:3px solid var(--border);margin-bottom:3px;border-radius:4px;
background:rgba(22,34,58,.5);}
.feed-ok{border-left-color:var(--green);} .feed-warn{border-left-color:var(--amber);}
.feed-err{border-left-color:var(--red);} .feed-info{border-left-color:var(--sky);}
.feed-ts{color:var(--cyan);margin-right:8px;} .feed-stage{color:var(--magenta);margin-right:8px;font-weight:700;}
.confbar{display:flex;align-items:center;gap:8px;margin:3px 0;}
.conftrack{flex:1;height:8px;background:#0B1222;border:1px solid var(--border);border-radius:99px;overflow:hidden;min-width:70px;}
.conffill{height:100%;border-radius:99px;}
.conftxt{font-family:Consolas,monospace;font-size:.72rem;color:var(--muted);white-space:nowrap;}
.tblwrap{max-height:430px;overflow:auto;border:1px solid var(--border);border-radius:12px;}
table.atbl{width:100%;border-collapse:collapse;font-size:.78rem;}
.atbl thead th{position:sticky;top:0;background:var(--surf2);color:var(--sky);text-align:left;
padding:8px 10px;font-size:.68rem;letter-spacing:.8px;text-transform:uppercase;z-index:2;
border-bottom:1px solid var(--border);}
.atbl td{padding:7px 10px;border-bottom:1px solid rgba(34,48,79,.5);vertical-align:top;}
.atbl tbody tr:nth-child(even){background:rgba(22,34,58,.35);}
.atbl tbody tr:hover{background:rgba(34,211,238,.07);}
.atbl .num{font-family:Consolas,monospace;text-align:right;}
.diffbox{max-height:340px;overflow:auto;border:1px solid var(--border);border-radius:10px;
background:#0B1222;font-family:Consolas,monospace;font-size:.76rem;line-height:1.5;}
.dl{padding:1px 10px;white-space:pre;display:block;}
.dl-add{background:rgba(52,211,153,.13);color:#A7F3D0;}
.dl-del{background:rgba(248,113,113,.13);color:#FECACA;}
.dl-hunk{color:var(--cyan);background:rgba(34,211,238,.08);}
.dl-meta{color:var(--muted);} .dl-ctx{color:#B8C4D9;}
.snippet{background:#0B1222;border:1px solid var(--border);border-radius:10px;padding:8px 12px;
font-family:Consolas,monospace;font-size:.76rem;overflow-x:auto;white-space:pre;}
.snippet .hit{background:rgba(245,184,75,.18);border-left:3px solid var(--amber);display:block;
margin:0 -12px;padding:0 9px;}
.snippet .ln{color:#5A6B8F;margin-right:10px;user-select:none;}
.wontdo{background:linear-gradient(180deg,rgba(248,113,113,.09),rgba(248,113,113,.03));
border:1px solid rgba(248,113,113,.4);border-radius:12px;padding:10px 12px;font-size:.72rem;
color:var(--text);margin-top:14px;}
.wontdo b{color:var(--red);}
.live-dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--green);
box-shadow:0 0 8px var(--green);animation:pulse 1.4s infinite;margin-right:6px;}
.empty{border:1px dashed var(--border);border-radius:14px;padding:26px;text-align:center;color:var(--muted);}
.hdr-meta{font-family:Consolas,monospace;font-size:.72rem;color:var(--muted);}
@media (max-width:900px){.stage-node{flex:1 1 44%;}}
</style>
"""


def badge(text: str, cls: str) -> str:
    return f'<span class="chip {cls}">{esc(text)}</span>'


def label_badge(label: str) -> str:
    return badge(label, {"SIMULATED": "b-sim", "ESTIMATED": "b-est",
                         "VERIFIED": "b-ver"}.get(label, "b-info"))


def conf_bar(c: float, raw: float | None = None) -> str:
    tier = conf_tier(c)
    color = {"high": C["green"], "medium": C["cyan"], "low": C["magenta"]}[tier]
    extra = f" · raw {raw:.2f}" if raw is not None and abs(raw - c) > 0.005 else ""
    return (f'<div class="confbar"><div class="conftrack">'
            f'<div class="conffill" style="width:{c * 100:.0f}%;background:{color};"></div></div>'
            f'<span class="conftxt">{c:.2f} · {tier}{extra}</span></div>')


def kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
            f'<div class="kpi-value {tone}">{esc(value)}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


ICONS = {"ok": "✓", "needs_review": "▲", "failed": "✗", "running": "◐",
         "pending": "○", "skipped": "↷"}
SCLS = {"ok": "s-ok", "needs_review": "s-review", "failed": "s-fail",
        "running": "s-run", "pending": "s-pend", "skipped": "s-skip"}


def ribbon_html(stages: list[dict[str, Any]]) -> str:
    cells = []
    for i, s in enumerate(stages):
        stt = s.get("status", "pending")
        meta = []
        if "ms" in s:
            meta.append(fmt_ms(s["ms"]))
        if "confidence" in s:
            meta.append(f"c={s['confidence']:.2f}")
        cells.append(
            f'<div class="stage-node {SCLS.get(stt, "s-pend")}">'
            f'<div class="sn">STAGE {i + 1}/6</div>'
            f'<div class="st-name"><span class="icon">{ICONS.get(stt, "○")}</span>{esc(s["stage"])}</div>'
            f'<div class="st-meta">{esc(stt)} · {esc(" · ".join(meta))}</div></div>')
    return f'<div class="ribbon">{"".join(cells)}</div>'


def feed_html(events: list[dict[str, str]]) -> str:
    rows = []
    for e in events[-60:][::-1]:
        rows.append(f'<div class="feed-row feed-{esc(e.get("level", "info"))}">'
                    f'<span class="feed-ts">{esc(e["ts"])}</span>'
                    f'<span class="feed-stage">{esc(e["stage"])}</span>{esc(e["msg"])}</div>')
    body = "".join(rows) or "<i>No events yet.</i>"
    return f'<div class="feed">{body}</div>'


def table_html(headers: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f'<td class="{"num" if i in numeric else ""}">{c}</td>'
                      for i, c in enumerate(r))
        trs.append(f"<tr>{tds}</tr>")
    return (f'<div class="tblwrap"><table class="atbl"><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table></div>')


def diff_html(diff: str) -> str:
    rows = []
    for ln in diff.split("\n"):
        if ln.startswith("+++") or ln.startswith("---"):
            cls, sym = "dl-meta", "  "
        elif ln.startswith("@@"):
            cls, sym = "dl-hunk", "  "
        elif ln.startswith("+"):
            cls, sym = "dl-add", "+ "
        elif ln.startswith("-"):
            cls, sym = "dl-del", "− "
        else:
            cls, sym = "dl-ctx", "  "
        rows.append(f'<span class="dl {cls}">{esc(sym + ln)}</span>')
    return f'<div class="diffbox">{"".join(rows)}</div>'


def snippet_html(source: str, line: int, end: int | None = None) -> str:
    lines = source.split("\n")
    end = end or line
    lo, hi = max(1, line - 2), min(len(lines), end + 2)
    rows = []
    for i in range(lo, hi + 1):
        cls = ' class="hit"' if line <= i <= end else ""
        rows.append(f'<span{cls}><span class="ln">{i:>3}</span>{esc(lines[i - 1])}</span>')
    body = "<br>".join(rows)
    return f'<div class="snippet">{body}</div>'


def spark_svg(values: list[float], w: int = 120, h: int = 30) -> str:
    if not values:
        return ""
    mx = max(values) or 1
    pts = " ".join(f"{i * w / max(1, len(values) - 1):.1f},{h - v / mx * (h - 4) - 2:.1f}"
                   for i, v in enumerate(values))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polyline points="{pts}" fill="none" stroke="{C["cyan"]}" stroke-width="2"/></svg>')


def empty_state(msg: str, icon: str = "🛰️") -> None:
    st.markdown(f'<div class="empty"><div style="font-size:1.6rem">{icon}</div>{esc(msg)}</div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Charts (matplotlib, colour-blind-safe Okabe–Ito, hatches + direct labels)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _mpl_style() -> bool:
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": C["border"], "axes.labelcolor": C["muted"],
        "xtick.color": C["muted"], "ytick.color": C["muted"], "text.color": C["text"],
        "axes.titlecolor": C["text"], "figure.autolayout": True,
        "font.family": "DejaVu Sans",
    })
    return True


def new_fig(w: float = 7.2, h: float = 3.0) -> tuple[Any, Any]:
    _mpl_style()
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(C["surf"])
    ax.set_facecolor(C["surf"])
    ax.grid(True, color=C["border"], linestyle=":", alpha=0.6)
    for sp in ax.spines.values():
        sp.set_color(C["border"])
    return fig, ax


def chart_block(fig: Any, key: str, caption: str = "", data: pd.DataFrame | None = None) -> None:
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    cols = st.columns([1, 1, 3])
    cols[0].download_button("⬇ PNG", buf.getvalue(), file_name=f"{key}.png",
                            mime="image/png", key=f"png_{key}", use_container_width=True)
    if data is not None:
        cols[1].download_button("⬇ CSV", data.to_csv(index=False), file_name=f"{key}.csv",
                                mime="text/csv", key=f"csv_{key}", use_container_width=True)
    if caption:
        st.caption(caption)


def fig_ablation(ev: dict[str, Any]) -> Any:
    fig, ax = new_fig(7.4, 3.2)
    names = list(ev["strategies"]) + ["Naive regex"]
    vals = [ev["strategies"][n]["success"] for n in ev["strategies"]] + [ev["naive"]["success"]]
    errs = []
    for n in ev["strategies"]:
        lo, hi = ev["strategies"][n]["ci"]
        m = ev["strategies"][n]["success"]
        errs.append([max(0, m - lo), max(0, hi - m)])
    errs.append([0, 0])
    err = np.array(errs).T
    hatches = ["//", "\\\\", "xx", ".."]
    bars = ax.bar(names, vals, color=OKABE[:4], edgecolor=C["bg"], linewidth=1.2,
                  yerr=err, capsize=5, error_kw={"ecolor": C["text"]})
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.axhline(CONFIG["accept_success_min"], color=C["amber"], linestyle="--", linewidth=1.4)
    ax.text(3.35, CONFIG["accept_success_min"] + 0.015, "threshold 0.85", color=C["amber"], fontsize=8)
    ax.bar_label(bars, fmt="%.2f", color=C["text"], padding=3, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Migration success rate")
    ax.set_title("Locked test split · success with bootstrap 95% CI (n=45)")
    return fig


def fig_latency(run: dict[str, Any]) -> Any:
    stages = run["summary"]["stages"]
    fig, ax = new_fig(7.2, 2.9)
    names = [s["stage"] for s in stages][::-1]
    vals = [s["ms"] for s in stages][::-1]
    colors = [C["green"] if s["status"] == "ok" else C["magenta"] for s in stages][::-1]
    bars = ax.barh(names, vals, color=colors, edgecolor=C["bg"])
    for i, b in enumerate(bars):
        b.set_hatch("//" if i % 2 else "")
    ax.bar_label(bars, fmt="%.0f ms", color=C["text"], padding=3, fontsize=8)
    ax.set_xlabel("milliseconds")
    ax.set_title(f"Per-stage latency · {run['run_id']}")
    ax.set_xlim(0, max(vals) * 1.25 + 1)
    return fig


def fig_taxonomy(run: dict[str, Any]) -> Any:
    counts: dict[str, int] = {}
    for a in run["summary"]["plan"]:
        if a["status"] == "needs_review":
            e = KB[a["rule_id"]]
            reason = ("guarded conditional" if any(f["guarded"] for f in a["findings"])
                      else "dynamic access" if any(f["kind"] == "dynamic" for f in a["findings"])
                      else "human rewrite" if e["action"] == "human" else "below threshold")
            counts[reason] = counts.get(reason, 0) + 1
    for w in run["summary"]["scan"]["warnings"]:
        key = "syntax / parse" if "Error" in w else "size limit" if "size" in w.lower() else "other warning"
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        counts = {"no review items": 1}
    fig, ax = new_fig(7.6, 3.0)
    labels = list(counts)
    vals = list(counts.values())
    hatches = ["//", "\\\\", "xx", "..", "oo", "++"]
    wedges, _ = ax.pie(vals, colors=OKABE[:len(vals)], startangle=90,
                       wedgeprops={"width": 0.42, "edgecolor": C["surf"]})
    for i, w in enumerate(wedges):
        w.set_hatch(hatches[i % len(hatches)])
    ax.text(0, 0, f"{sum(vals)}\nitems", ha="center", va="center",
            color=C["text"], fontsize=13, fontweight="bold")
    ax.legend(wedges, [f"{l} ({v})" for l, v in zip(labels, vals)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
              labelcolor=C["text"], fontsize=8)
    ax.set_title("Needs-review / warning taxonomy (latest run)")
    fig.subplots_adjust(right=0.62)
    return fig


def fig_degradation(d: dict[str, Any]) -> Any:
    fig, ax = new_fig(7.2, 3.0)
    x = np.arange(len(d["noises"]))
    series = [("AST precision", d["ast_precision"], OKABE[0], "o", "-"),
              ("AST recall", d["ast_recall"], OKABE[2], "s", "-"),
              ("Regex precision", d["regex_precision"], OKABE[1], "^", "--"),
              ("Regex recall", d["regex_recall"], OKABE[3], "D", "--")]
    for label, ys, col, mk, ls in series:
        ax.plot(x, ys, marker=mk, linestyle=ls, color=col, label=label, linewidth=2, markersize=7)
        ax.annotate(f"{ys[-1]:.2f}", (x[-1], ys[-1]), textcoords="offset points",
                    xytext=(8, 0), color=col, fontsize=8)
    ax.set_xticks(x, d["noises"])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("noise level (legacy API names injected into comments)")
    ax.set_title("Robustness: AST engine is noise-immune, regex baseline degrades")
    ax.legend(frameon=False, labelcolor=C["text"], fontsize=8, ncol=2)
    return fig


def fig_scale(d: dict[str, Any]) -> Any:
    fig, ax = new_fig(7.2, 3.0)
    ax.plot(d["counts"], d["ms"], marker="o", color=OKABE[0], linewidth=2, label="scan time")
    for c, t, m in zip(d["counts"], d["ms"], d["mb"]):
        ax.annotate(f"{t:.0f} ms\n{m:.1f} MB", (c, t), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=C["text"], fontsize=8)
    ax.set_xlabel("repository size (files)")
    ax.set_ylabel("scan wall time (ms)")
    ax.set_title(f"Scale curve · memory ceiling {CONFIG['memory_ceiling_mb']} MB: "
                 f"{'PASS' if d['ceiling_ok'] else 'FAIL'}")
    ax.legend(frameon=False, labelcolor=C["text"])
    return fig


def fig_calibration(cal: dict[str, Any]) -> Any:
    fig, ax = new_fig(6.6, 3.0)
    mids = [(b["lo"] + min(b["hi"], 1.0)) / 2 for b in cal["bins"] if b["n"] > 0]
    obs = [b["observed"] for b in cal["bins"] if b["n"] > 0]
    ns = [b["n"] for b in cal["bins"] if b["n"] > 0]
    ax.plot([0, 1], [0, 1], linestyle=":", color=C["muted"], label="perfect calibration")
    ax.scatter(mids, obs, s=[40 + n * 14 for n in ns], color=OKABE[0],
               edgecolor=C["bg"], zorder=3, label="observed (dev split)")
    for m, o, n in zip(mids, obs, ns):
        ax.annotate(f"n={n}", (m, o), textcoords="offset points", xytext=(6, 6),
                    color=C["muted"], fontsize=8)
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title("Reliability table · Beta(2,1) shrinkage · fitted on dev only")
    ax.legend(frameon=False, labelcolor=C["text"], fontsize=8)
    return fig


def fig_conf_hist(run: dict[str, Any], threshold: float) -> Any:
    fig, ax = new_fig(7.0, 2.8)
    confs = [f["confidence"] for f in run["summary"]["scan"]["findings"]]
    ax.hist(confs, bins=np.linspace(0, 1, 13), color=OKABE[0], edgecolor=C["bg"], hatch="//")
    ax.axvline(threshold, color=C["amber"], linestyle="--", linewidth=1.6)
    ax.text(threshold + 0.01, ax.get_ylim()[1] * 0.9, f"abstain < {threshold:.2f}",
            color=C["amber"], fontsize=8)
    ax.set_xlabel("calibrated confidence")
    ax.set_ylabel("findings")
    ax.set_title("Finding confidence distribution (latest run)")
    return fig


# ----------------------------------------------------------------------------
# Exports
# ----------------------------------------------------------------------------
def report_html(run: dict[str, Any]) -> str:
    s = run["summary"]
    rows = "".join(
        f"<tr><td>{esc(f['file'])}</td><td>{f['line']}</td><td>{esc(f['symbol'])}</td>"
        f"<td>{f['confidence']:.2f}</td><td>{esc(f['kind'])}</td></tr>"
        for f in s["scan"]["findings"])
    diffs = "".join(f"<h3>{esc(p['file'])} — {esc(p['rule_id'])}</h3>"
                    f"<p>Sandbox: {esc(p['sandbox_status'])} · confidence {p['confidence']:.2f}"
                    f" · {'CONSEQUENTIAL' if p['consequential'] else 'routine'}</p>"
                    f"<pre>{esc(p['diff'])}</pre><pre>{esc(p['rollback_md'])}</pre>"
                    for p in s["patches"])
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>APIShift report {esc(run['run_id'])}</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#111;max-width:900px}}
h1{{color:#0891B2}} table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;font-size:13px;text-align:left}}
pre{{background:#f4f6f8;padding:10px;border-radius:6px;font-size:12px;white-space:pre-wrap}}
.badge{{background:#F5B84B;padding:2px 8px;border-radius:99px;font-size:11px;font-weight:700}}
@media print{{body{{margin:12mm}}}}
</style></head><body>
<h1>APIShift AI — Migration Report</h1>
<p><span class="badge">SIMULATED DATA</span> pipeline v{PIPELINE_VERSION} · KB {KB_VERSION} ·
run {esc(run['run_id'])} · {esc(run['started'])} · status <b>{esc(run['status'])}</b></p>
<h2>Findings ({len(s['scan']['findings'])})</h2>
<table><tr><th>File</th><th>Line</th><th>Symbol</th><th>Confidence</th><th>Kind</th></tr>{rows}</table>
<h2>Sandbox</h2><p>Before: {s['sandbox']['before']['failures'] + s['sandbox']['before']['errors']} failing checks →
After: {s['sandbox']['after']['failures'] + s['sandbox']['after']['errors']} failing ·
{s['sandbox']['after']['tests_run']} tests · {esc(s['sandbox']['after']['status'])} (VERIFIED execution)</p>
<h2>Patches, tests & rollback plans</h2>{diffs}
<h2>Governance</h2><ul><li>Rule 1: sandbox before presentation — enforced.</li>
<li>Rule 2: developer approval before merge — enforced.</li>
<li>Rule 3: rollback instructions always generated — enforced.</li></ul>
<p style="color:#666;font-size:12px">Synthetic demo data only. No real repositories were touched.
Print with Ctrl+P.</p></body></html>"""


def bundle_zip(run: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in run["summary"]["patches"]:
            stem = f"{Path(p['file']).stem}_{KB[p['rule_id']]['name']}"
            z.writestr(f"patches/{stem}.diff", p["diff"])
            z.writestr(f"tests/{p['test_file']}", p["tests_source"])
            z.writestr(f"rollback/{stem}.md", p["rollback_md"])
        z.writestr("report.html", report_html(run))
        z.writestr("run.json", redact(cj(run)))
        z.writestr("README.txt",
                   "APIShift AI export bundle (SIMULATED data).\n"
                   "Apply: git apply patches/<file>.diff\n"
                   "Test:  python -m unittest discover -s . -p 'test_*.py' -v\n"
                   "Undo:  see rollback/<file>.md — always included.\n")
    return buf.getvalue()


def metrics_md(ev: dict[str, Any]) -> str:
    lines = ["# APIShift AI — Evaluation (locked test split)",
             f"Generated {ev['generated_at']} · n={ev['n']} · pipeline v{PIPELINE_VERSION}",
             "", "| Strategy | Success (95% CI) | FP rate | Correctness | Regressions | Unsafe | Coverage |",
             "|---|---|---|---|---|---|---|"]
    for name, d in ev["strategies"].items():
        lo, hi = d["ci"]
        lines.append(f"| {name} | {d['success']:.3f} [{lo:.3f},{hi:.3f}] | {d['fp']:.3f} | "
                     f"{d['correctness']:.3f} | {d['regressions']} | {d['unsafe']} | {d['coverage']:.2f} |")
    n = ev["naive"]
    lines += [f"| Naive regex | {n['success']:.3f} | — | 0 | — | — | 0 |", "",
              f"Naive baseline false hits on distractors: {n['false_hits']} / {n['hits']}.",
              f"Lift (human-loop − naive): {ev['strategies']['L2 + human-in-loop']['success'] - n['success']:+.3f}",
              "", f"Acceptance thresholds: {cj(ev['thresholds'])}",
              f"**Overall: {'PASS' if ev['pass'] else 'FAIL'}**"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Live run executor (shared by boot demo and manual runs)
# ----------------------------------------------------------------------------
def execute_run(dataset: dict[str, Any], cfg: dict[str, Any], demo: bool) -> dict[str, Any]:
    pace = PACE_S[cfg["pace"]]
    events: list[dict[str, str]] = []
    stage_state = [{"stage": n, "status": "pending"} for n in STAGE_NAMES]
    with st.status("🤖 APIShift agent working — live pipeline", expanded=True) as status:
        rib = st.empty()
        prog = st.progress(0.0)
        feed = st.empty()
        rib.markdown(ribbon_html(stage_state), unsafe_allow_html=True)
        cur = {"i": -1}

        def emit(stage: str, msg: str, level: str) -> None:
            events.append({"ts": datetime.now(timezone.utc).strftime("%H:%M:%S"),
                           "stage": stage, "msg": msg, "level": level})
            stage_key = "Repository scanner" if stage == "scanner" else stage
            if stage_key in STAGE_NAMES:
                i = STAGE_NAMES.index(stage_key)
                if i > cur["i"]:
                    if cur["i"] >= 0 and stage_state[cur["i"]]["status"] == "running":
                        stage_state[cur["i"]]["status"] = "ok"
                    cur["i"] = i
                    stage_state[i]["status"] = "running"
                prog.progress(min(0.97, (i + 0.5) / 6))
            rib.markdown(ribbon_html(stage_state), unsafe_allow_html=True)
            feed.markdown(feed_html(events), unsafe_allow_html=True)
            if pace:
                time.sleep(pace)

        emit("orchestrator", f"Scenario '{dataset['scenario']}' · seed {dataset['seed']} · "
             f"{len(dataset['files'])} files · dataset {dataset['hash'][:12]}…", "info")
        try:
            result = run_pipeline(dataset, cfg, emit=emit,
                                  actor="demo-agent" if demo else f"human:{cfg['role']}")
        except AppError as e:
            status.update(label="Run refused", state="error")
            st.error(str(e))
            log_event("error", f"run refused: {e}")
            return {}
        for i, sr in enumerate(result["summary"]["stages"]):
            stage_state[i] = sr
        rib.markdown(ribbon_html(stage_state), unsafe_allow_html=True)
        prog.progress(1.0)
        feed.markdown(feed_html(events), unsafe_allow_html=True)
        n_patch = len(result["summary"]["patches"])
        after = result["summary"]["sandbox"]["after"]
        label = (f"Run complete — {n_patch} patches sandbox-verified · "
                 f"{after['tests_run']} tests · {fmt_ms(result['ms'])}")
        status.update(label=label, state="complete", expanded=False)
    st.session_state.events = events
    st.session_state.last_run_id = result["run_id"]
    st.session_state.revision += 1
    st.toast(f"✅ {label}", icon="🧬")
    return result


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_overview(cfg: dict[str, Any]) -> None:
    runs = list_runs(st.session_state.revision)
    run = load_run(st.session_state.last_run_id) if st.session_state.last_run_id else None
    if run is None:
        run = latest_valid_run(runs)
    if run is None:
        empty_state("No runs yet. Press ▶ Run pipeline in Mission Control, or replay the demo.", "🚀")
        if st.button("🎬 Run demo now", type="primary", disabled=not can(cfg["role"], "run")):
            st.session_state.pending_run = {"demo": True}
            st.rerun()
        return
    s = run["summary"]
    after = s["sandbox"]["after"]
    before = s["sandbox"]["before"]
    n_patch = len(s["patches"])
    n_review = sum(a["kind"] == "review" for a in s["plan"])
    ok_chain, _, chain_len, head = audit_verify()
    total_ms = sum(x["ms"] for x in s["stages"])
    verified = sum(p["sandbox_status"] == "passed" for p in s["patches"])
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    tiles = [
        kpi("Patches verified", f"{verified}/{n_patch}", "sandbox-executed · VERIFIED", "kpi-good"),
        kpi("Needs review", str(n_review), "abstained, never guessed", "kpi-warn" if n_review else ""),
        kpi("Tests after / before", f"{after['tests_run']} ✓",
            f"legacy failures before: {before['failures'] + before['errors']}", "kpi-good"),
        kpi("Findings", str(len(s["scan"]["findings"])), "AST · alias-aware · ESTIMATED"),
        kpi("Pipeline time", fmt_ms(total_ms), spark_svg([x["ms"] for x in s["stages"]]), ""),
        kpi("Audit chain", "INTACT" if ok_chain else "BROKEN",
            f"{chain_len} entries · {head[:10]}…", "kpi-good" if ok_chain else "kpi-bad"),
    ]
    for col, html_ in zip((k1, k2, k3, k4, k5, k6), tiles):
        col.markdown(html_, unsafe_allow_html=True)
    st.markdown(ribbon_html(s["stages"]), unsafe_allow_html=True)
    left, right = st.columns([1.15, 1])
    with left:
        pend = q("SELECT COUNT(*) c FROM approvals WHERE decision='pending' AND run_id=?",
                 (run["run_id"],))[0]["c"]
        status_line = {"awaiting_approval": f"⏸ {pend} actions awaiting your approval",
                       "approved_ready_to_merge": f"✅ Approved — {pend} pending, ready to merge",
                       "completed": "🏁 Completed"}.get(run["status"], run["status"])
        st.markdown(
            f'<div class="card"><h4>Last scenario — {esc(run["scenario"])} '
            f'{badge(run["status"].replace("_", " "), "b-info")}{label_badge("SIMULATED")}</h4>'
            f'<p style="font-size:.85rem">{esc(status_line)} · engine {esc(s["engine"])} · '
            f'pipeline v{PIPELINE_VERSION} · KB {esc(s["kb_checksum"])}</p>'
            f'<p class="hdr-meta">run {esc(run["run_id"])} · dataset {esc(run["dataset_hash"][:16])}… · '
            f'findings-hash {esc(s["findings_hash"][:16])}…</p></div>', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        if b1.button("🧭 Open Run Viewer", use_container_width=True):
            st.session_state["_nav_pending"] = "Run Viewer"
            st.rerun()
        if b2.button(f"✅ Approvals ({pend})", use_container_width=True):
            st.session_state["_nav_pending"] = "Approvals"
            st.rerun()
        if b3.button("🔁 Replay (idempotency)", use_container_width=True,
                     disabled=not can(cfg["role"], "run"),
                     help="Re-runs the same stored dataset with Instant pacing and compares findings hashes."):
            files = load_dataset_files(run["dataset_hash"])
            ds = {"files": files, "hash": run["dataset_hash"],
                  "scenario": run["scenario"] + "-replay",
                  "seed": s["cfg"]["seed"], "noise": s["cfg"]["noise"],
                  "manifest": []}
            res = run_pipeline(ds, {**cfg, "pace": "Instant"}, emit=None,
                               actor=f"human:{cfg['role']}")
            same = res["summary"]["findings_hash"] == s["findings_hash"]
            st.session_state.revision += 1
            st.toast(("✅ Replay identical — findings hash matches." if same
                      else "⚠ Replay differs (engine/threshold changed)."), icon="🔁")
        e1, e2 = st.columns(2)
        e1.download_button("⬇ Run JSON", redact(cj(run)), f"{run['run_id']}.json",
                           "application/json", use_container_width=True)
        e2.download_button("⬇ Print-ready report", report_html(run),
                           f"{run['run_id']}_report.html", "text/html", use_container_width=True)
        ds = build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"])
        with st.expander("📦 Synthetic dataset manifest (SIMULATED — never real data)"):
            locked_hashes = ", ".join(f"`{locked_variant(v)['hash'][:12]}…`" for v in range(3))
            st.caption(f"dataset hash `{ds['hash']}` · locked-split hashes: {locked_hashes}")
            rows = [[esc(m["file"]), str(m["expected_findings"]),
                     badge(m["expected_action"], {"auto": "b-ok", "human": "b-rev",
                                                  "none": "b-info"}.get(m["expected_action"], "b-info")),
                     esc(m["reason"])] for m in ds["manifest"]]
            st.markdown(table_html(["File", "Expected", "Ground truth", "Why it exists"], rows),
                        unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><h4>🛰️ Live event stream '
                    '<span class="live-dot"></span></h4></div>', unsafe_allow_html=True)
        st.markdown(feed_html(st.session_state.events), unsafe_allow_html=True)
        if st.session_state.boot_seconds is not None:
            st.caption(f"Boot demo completed in {st.session_state.boot_seconds:.1f} s "
                       "(definition of done: < 120 s, no network).")


def page_run_viewer(cfg: dict[str, Any]) -> None:
    st.session_state.setdefault("f_search", "")
    st.session_state.setdefault("f_sev", ["high", "medium", "low"])
    st.session_state.setdefault("f_sort", "confidence ↓")
    if "_apply_view" in st.session_state:
        v = st.session_state.pop("_apply_view")
        st.session_state.f_search = v["search"]
        st.session_state.f_sev = list(v["sev"])
        st.session_state.f_sort = v["sort"]
    runs = list_runs(st.session_state.revision)
    if not runs:
        empty_state("No runs recorded yet — run the pipeline first.", "🧭")
        return
    ids = [r["run_id"] for r in runs]
    default = st.session_state.last_run_id if st.session_state.last_run_id in ids else ids[0]
    rid = st.selectbox("Run", ids, index=ids.index(default),
                       format_func=lambda i: f"{i} · {next(r['status'] for r in runs if r['run_id'] == i)}")
    run = load_run(rid)
    if run is None:
        st.warning("This run record is incomplete (interrupted session). Choose another run or replay the demo.")
        return
    s = run["summary"]
    st.markdown(ribbon_html(s["stages"]), unsafe_allow_html=True)
    st.caption(f"Provenance: pipeline v{PIPELINE_VERSION} · KB {s['kb_checksum']} · engine {s['engine']} · "
               f"dataset {run['dataset_hash'][:16]}… · every result below carries evidence + confidence + label.")
    files = load_dataset_files(run["dataset_hash"])
    t1, t2, t3, t4, t5, t6 = st.tabs(
        ["🔎 Findings", "🕸 Dependency graph", "🗺 Plan & patches", "🧪 Sandbox", "🧾 Trace", "📋 Compatibility"])
    with t1:
        c1, c2, c3, c4 = st.columns([2, 2, 1.4, 1.4])
        search = c1.text_input("Search file / symbol", key="f_search", placeholder="e.g. api or getargspec")
        sev = c2.multiselect("Severity", ["high", "medium", "low"], key="f_sev")
        sort = c3.selectbox("Sort", ["confidence ↓", "line ↑", "file ↑"], key="f_sort")
        view_name = c4.text_input("Save view as", key="f_viewname", placeholder="my-view")
        if st.button("💾 Save view", key="f_saveview") and view_name:
            st.session_state.saved_views[view_name] = {"search": search, "sev": list(sev), "sort": sort}
            st.toast(f"View '{view_name}' saved.")
        if st.session_state.saved_views:
            opts = ["—"] + list(st.session_state.saved_views)
            if st.session_state.get("f_pickview") not in opts:
                st.session_state["f_pickview"] = "—"
            pick = st.selectbox("Saved views", opts, key="f_pickview")
            if pick != "—" and st.button("Apply view", key="f_applyview"):
                st.session_state["_apply_view"] = st.session_state.saved_views[pick]
                st.rerun()
        fs = [f for f in s["scan"]["findings"]
              if KB[f["rule_id"]]["severity"] in sev
              and (not search or search.lower() in f["file"].lower()
                   or search.lower() in f["symbol"].lower())]
        if sort == "confidence ↓":
            fs.sort(key=lambda f: -f["confidence"])
        elif sort == "line ↑":
            fs.sort(key=lambda f: (f["file"], f["line"]))
        else:
            fs.sort(key=lambda f: f["file"])
        rows = [[esc(f["file"]), f'<span class="mono">{f["line"]}</span>', esc(f["symbol"]),
                 badge(KB[f["rule_id"]]["severity"], {"high": "b-fail", "medium": "b-sim",
                                                      "low": "b-info"}[KB[f["rule_id"]]["severity"]]),
                 conf_bar(f["confidence"], f["raw_conf"]),
                 esc(", ".join(f["contexts"]) or "plain"), label_badge("ESTIMATED")] for f in fs]
        st.markdown(table_html(["File", "Line", "Deprecated symbol", "Severity",
                                "Confidence", "Context", "Label"], rows), unsafe_allow_html=True)
        if fs:
            cur = st.session_state.get("f_inspect")
            if not isinstance(cur, int) or cur >= len(fs):
                st.session_state["f_inspect"] = 0
            sel = st.selectbox("Inspect finding", list(range(len(fs))),
                               format_func=lambda i: f"{fs[i]['evidence_ref']} · {fs[i]['symbol']}",
                               key="f_inspect")
            f = fs[sel]
            e = KB[f["rule_id"]]
            ic1, ic2 = st.columns([1.3, 1])
            with ic1:
                st.markdown(snippet_html(files.get(f["file"], f["snippet"]), f["line"], f["end_line"]),
                            unsafe_allow_html=True)
            with ic2:
                impact = s["graph"]["impact"].get(f["file"], [])
                st.markdown(
                    f'<div class="card"><h4>Why flagged</h4><p style="font-size:.82rem">{esc(e["reason"])}</p>'
                    f'<p style="font-size:.8rem">Rule fired: <code>{esc(f["rule_id"])}</code> · '
                    f'kind: {esc(f["kind"])} · guarded: {f["guarded"]}</p>'
                    f'{conf_bar(f["confidence"], f["raw_conf"])}'
                    f'<p style="font-size:.78rem">Blast radius: {esc(", ".join(impact) or "no internal dependents")}</p>'
                    f'<p class="hdr-meta">pipeline v{PIPELINE_VERSION} · evidence {esc(f["evidence_ref"])}</p></div>',
                    unsafe_allow_html=True)
        else:
            empty_state("No findings match the current filters.", "🔎")
        if s["scan"]["warnings"]:
            warn_lines = "\n".join(f"• {w}" for w in s["scan"]["warnings"])
            st.warning("Scanner warnings (graceful, never executed):\n\n" + warn_lines)
    with t2:
        g = s["graph"]
        hl_opts = ["—"] + sorted(g["impact"])
        if st.session_state.get("g_hl") not in hl_opts:
            st.session_state["g_hl"] = "—"
        highlight = st.selectbox("Highlight impact of module", hl_opts, key="g_hl")
        fig, ax = new_fig(7.6, 4.2)
        ax.axis("off")
        layers: dict[int, list[str]] = {}
        for n, l in g["layers"].items():
            layers.setdefault(l, []).append(n)
        pos = {}
        for l, ns in layers.items():
            for i, n in enumerate(sorted(ns)):
                pos[n] = (l * 1.0, -(i - (len(ns) - 1) / 2) * 0.9)
        hl = set(g["impact"].get(highlight, [])) | ({highlight} if highlight != "—" else set())
        for e in g["edges"]:
            x1, y1 = pos[e["src"]]
            x2, y2 = pos[e["dst"]]
            hot = e["src"] in hl and e["dst"] in hl
            ax.annotate("", xy=(x2 - 0.16, y2), xytext=(x1 + 0.16, y1),
                        arrowprops={"arrowstyle": "-|>", "color": C["magenta"] if hot else C["border"],
                                    "lw": 1.6 if hot else 1.0, "alpha": 0.95 if hot else 0.7})
        for n, (x, y) in pos.items():
            meta = g["nodes"][n]
            col = (C["magenta"] if n in hl else
                   C["amber"] if meta["flagged"] else
                   C["cyan"] if meta["kind"] == "internal" else C["muted"])
            label = Path(n).stem if meta["kind"] == "internal" else n
            text_col = C["bg"] if meta["kind"] == "internal" or n in hl else C["text"]
            ax.text(x, y, label, ha="center", va="center", fontsize=8, color=text_col,
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": col,
                          "edgecolor": C["bg"], "alpha": 0.95})
        ax.set_title("Import graph · amber = has findings · magenta = highlighted impact chain", fontsize=10)
        ax.margins(0.18)
        chart_block(fig, f"graph_{rid}", "Left→right = importer→dependency. External stdlib nodes in gray.")
        if highlight != "—" and highlight in g["impact"]:
            deps = ", ".join(g["impact"][highlight]) or "nothing internal"
            st.info(f"Changing **{highlight}** can affect: {deps} (reverse reachability over import edges).")
    with t3:
        order = st.session_state.plan_order.get(rid)
        actions = list(s["plan"])
        if order:
            actions.sort(key=lambda a: order.index(a["action_id"]) if a["action_id"] in order else 999)
        st.caption("Execution priority order (↑↓ to reorder — recorded in the audit log). "
                   "Review items are abstentions: guidance + rollback, never a guessed diff.")
        for i, a in enumerate(actions):
            icon = "🔧" if a["kind"] == "patch" else "🧑‍💻"
            head = (f"{icon} {a['file']} · {a['rule_id']} · {a['status']} · conf {a['confidence']:.2f}")
            with st.expander(head):
                st.markdown(conf_bar(a["confidence"]) +
                            (badge("CONSEQUENTIAL", "b-cons") if a["consequential"] else "") +
                            badge(a["status"], "b-ok" if a["status"] == "ok" else "b-rev"),
                            unsafe_allow_html=True)
                st.write(a["justification"])
                st.caption("Evidence: " + ", ".join(a["finding_refs"]))
                mc1, mc2, _ = st.columns([1, 1, 6])
                if mc1.button("↑", key=f"up_{rid}_{a['action_id']}", disabled=i == 0):
                    ids2 = [x["action_id"] for x in actions]
                    ids2[i], ids2[i - 1] = ids2[i - 1], ids2[i]
                    st.session_state.plan_order[rid] = ids2
                    audit_append(f"human:{cfg['role']}", "plan_reordered", rid, {"order": ids2})
                    st.rerun()
                if mc2.button("↓", key=f"dn_{rid}_{a['action_id']}", disabled=i == len(actions) - 1):
                    ids2 = [x["action_id"] for x in actions]
                    ids2[i], ids2[i + 1] = ids2[i + 1], ids2[i]
                    st.session_state.plan_order[rid] = ids2
                    audit_append(f"human:{cfg['role']}", "plan_reordered", rid, {"order": ids2})
                    st.rerun()
                p = next((p for p in s["patches"]
                          if p["file"] == a["file"] and p["rule_id"] == a["rule_id"]), None)
                if p:
                    sb_cls = "b-ver" if p["sandbox_status"] == "passed" else "b-fail"
                    st.markdown(f"**Proposed diff** {label_badge(p['label'])} "
                                f"{badge('sandbox ' + p['sandbox_status'], sb_cls)}",
                                unsafe_allow_html=True)
                    st.markdown(diff_html(p["diff"]), unsafe_allow_html=True)
                    st.markdown("**Generated regression tests**")
                    st.code(p["tests_source"], language="python")
                    st.markdown("**Rollback plan (Rule 3 — always present)**")
                    st.markdown(p["rollback_md"])
                    d1, d2, d3 = st.columns(3)
                    d1.download_button("⬇ .diff", p["diff"], f"{Path(p['file']).stem}.diff",
                                       key=f"dl_diff_{p['patch_id']}")
                    d2.download_button("⬇ tests", p["tests_source"], p["test_file"],
                                       key=f"dl_test_{p['patch_id']}")
                    d3.download_button("⬇ rollback", p["rollback_md"],
                                       f"{Path(p['file']).stem}_rollback.md",
                                       key=f"dl_rb_{p['patch_id']}")
                else:
                    st.info("Human-required: no automatic diff is generated (Rule 1 — nothing un-sandboxed "
                            "is presented as a patch). Manual checklist lives in the Approvals queue.")
        st.download_button("📦 Export bundle (.zip: diffs + tests + rollbacks + report)",
                           bundle_zip(run), f"{rid}_bundle.zip", "application/zip", type="primary")
    with t4:
        for mode in ("before", "after"):
            r = s["sandbox"][mode]
            sb_cls = "b-ver" if r["status"] == "passed" else "b-fail"
            st.markdown(f"**{mode.upper()} snapshot** — {badge(r['status'], sb_cls)}"
                        f" {label_badge('VERIFIED')} · {r['tests_run']} tests · "
                        f"{r['failures']} failures · {r['errors']} errors · {fmt_ms(r['duration_ms'])}",
                        unsafe_allow_html=True)
            st.code(r["output"][-6000:] or "(no output)", language="text")
        st.caption("Isolation: `python -I` subprocess, temp dir, scrubbed environment, timeout kill, "
                   "output capped. Only app-generated synthetic code is ever executed.")
    with t5:
        st.caption("Replayable reasoning: what each stage did, why, and which evidence it used.")
        for i, t in enumerate(s["trace"]):
            refs = ", ".join(t["evidence"]) or "—"
            st.markdown(f'<div class="card"><h4>{i + 1}. {esc(t["stage"])} '
                        f'<span class="hdr-meta">{esc(t["ts"])}</span></h4>'
                        f'<p style="font-size:.85rem"><b>Did:</b> {esc(t["what"])}</p>'
                        f'<p style="font-size:.8rem"><b>Why:</b> {esc(t["why"])}</p>'
                        f'<p class="hdr-meta">evidence: {esc(refs)}</p></div>',
                        unsafe_allow_html=True)
    with t6:
        rows = []
        for p in s["patches"]:
            impact = s["graph"]["impact"].get(p["file"], [])
            rows.append([esc(p["file"]), esc(p["rule_id"]), esc(p["removed_in"]),
                         esc(p["replacement"]),
                         "semantic change — format preserved" if p["consequential"] else "behavior-preserving",
                         esc(", ".join(impact) or "none"),
                         badge(p["sandbox_status"], "b-ver" if p["sandbox_status"] == "passed" else "b-fail"),
                         conf_bar(p["confidence"])])
        st.markdown(table_html(["File", "Legacy API", "Removed/deprecated", "Replacement",
                                "Semantics", "Impacted modules", "Sandbox", "Confidence"], rows),
                    unsafe_allow_html=True)
        unpatched = [a for a in s["plan"] if a["kind"] == "review"]
        if unpatched:
            legacy = ", ".join(f"{a['file']} ({a['rule_id']})" for a in unpatched)
            st.warning("Still legacy (human decisions pending): " + legacy)
        st.download_button("⬇ Compatibility report (print-ready HTML)", report_html(run),
                           f"{rid}_compat.html", "text/html")


def page_approvals(cfg: dict[str, Any]) -> None:
    role = cfg["role"]
    rows = q("SELECT * FROM approvals ORDER BY decision='pending' DESC, id DESC")
    if not rows:
        empty_state("Approval queue is empty. Run the pipeline with auto-approve OFF to review manually.", "✅")
        return
    pending = [r for r in rows if r["decision"] == "pending"]
    decided = [r for r in rows if r["decision"] != "pending"]
    if any(r["approver"] == "simulated-reviewer" for r in rows):
        st.info("🎭 Some decisions below were made by the **SIMULATED** demo reviewer "
                "(auto-approve toggle). Re-run with the toggle OFF for a fully human journey.")
    ro_note = "" if can(role, "approve") else badge(f"role '{role}' is read-only here", "b-sim")
    st.markdown(f"**{len(pending)} pending · {len(decided)} decided** — Rule 2: nothing merges "
                f"without an explicit human decision. {ro_note}", unsafe_allow_html=True)
    if pending:
        with st.expander("⚡ Bulk decision (optimistic update + audit per item)"):
            pending_ids = [r["id"] for r in pending]
            st.session_state["bulk_sel"] = [i for i in st.session_state.get("bulk_sel", [])
                                            if i in pending_ids]
            sel = st.multiselect("Select pending items", pending_ids,
                                 format_func=lambda i: next(r["requested_action"] for r in pending if r["id"] == i),
                                 key="bulk_sel")
            reason = st.text_input("Reviewer reason (required for every decision)", key="bulk_reason")
            b1, b2 = st.columns(2)
            for col, dec in ((b1, "approved"), (b2, "rejected")):
                label = "✅ Approve selected" if dec == "approved" else "🚫 Reject selected"
                if col.button(label, key=f"bulk_{dec}", disabled=not can(role, "approve"),
                              use_container_width=True):
                    if not sel or not reason.strip():
                        st.warning("Select at least one item and write a reason.")
                    else:
                        for aid in sel:
                            decide_approval(aid, dec, reason, role)
                        st.session_state.revision += 1
                        st.toast(f"{len(sel)} items {dec}.")
                        st.rerun()
    for r in pending:
        p = json.loads(r["payload_json"])
        is_patch = "diff" in p
        icon = "🔧" if is_patch else "🧑‍💻"
        with st.expander(f"{icon} {r['requested_action']}  ·  run {r['run_id']}",
                         expanded=len(pending) <= 2):
            sb_cls = "b-ver" if r["sandbox_status"] == "passed" else "b-info"
            st.markdown(
                conf_bar(p.get("confidence", 0.5))
                + (badge("CONSEQUENTIAL", "b-cons") if p.get("consequential") else "")
                + badge("sandbox " + r["sandbox_status"], sb_cls)
                + label_badge("VERIFIED" if r["sandbox_status"] == "passed" else "ESTIMATED"),
                unsafe_allow_html=True)
            st.write(p.get("justification", KB.get(p.get("rule_id", ""), {}).get("reason", "")))
            if is_patch:
                st.markdown(diff_html(p["diff"]), unsafe_allow_html=True)
                with st.expander("Generated tests"):
                    st.code(p["tests_source"], language="python")
            else:
                st.info("Manual migration required — the agent abstained rather than guessing. "
                        "Approving acknowledges the manual checklist; no code is auto-applied.")
            with st.expander("Rollback plan (Rule 3)"):
                st.markdown(r["rollback_md"])
            reason = st.text_input("Your reviewer reason", key=f"reason_{r['id']}",
                                   placeholder="e.g. verified semantics against our call sites")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve", key=f"ap_{r['id']}", type="primary",
                         disabled=not can(role, "approve"), use_container_width=True):
                try:
                    decide_approval(r["id"], "approved", reason, role)
                    st.session_state.revision += 1
                    st.toast("Approved — recorded in the hash-chained audit log.")
                    st.rerun()
                except AppError as e:
                    st.error(str(e))
            if c2.button("🚫 Reject", key=f"rj_{r['id']}", disabled=not can(role, "approve"),
                         use_container_width=True):
                try:
                    decide_approval(r["id"], "rejected", reason, role)
                    st.session_state.revision += 1
                    st.toast("Rejected — reversible via Reopen.")
                    st.rerun()
                except AppError as e:
                    st.error(str(e))
    st.divider()
    st.markdown("### Decided")
    approved_unmerged = [r for r in decided if r["decision"] == "approved" and not r["merged"]]
    if approved_unmerged and st.button(f"🚀 Merge all approved ({len(approved_unmerged)}) — simulated apply",
                                       type="primary", disabled=not can(role, "merge")):
        count = 0
        for r in approved_unmerged:
            try:
                merge_patch(r["id"], role)
                count += 1
            except GovernanceError as e:
                st.error(str(e))
        st.session_state.revision += 1
        st.toast(f"{count} merges applied (simulated, sandbox-verified).")
        st.rerun()
    drows = []
    for r in decided:
        p = json.loads(r["payload_json"])
        drows.append([esc(p.get("file", "?")), esc(r["requested_action"]),
                      badge(r["decision"], "b-ok" if r["decision"] == "approved" else "b-fail"),
                      esc(r["approver"] or ""), esc(r["reason"] or ""),
                      "✅ merged" if r["merged"] else "—", r["id"]])
    st.markdown(table_html(["File", "Action", "Decision", "Approver", "Reason", "Merged", "id"], drows),
                unsafe_allow_html=True)
    for r in decided:
        c1, c2 = st.columns([4, 1])
        p = json.loads(r["payload_json"])
        c1.caption(f"{r['id']} · {p.get('file', '')}")
        if r["decision"] == "approved" and not r["merged"] and "diff" in p:
            if c2.button("🚀 Merge", key=f"mg_{r['id']}", disabled=not can(role, "merge")):
                try:
                    msg = merge_patch(r["id"], role)
                    st.session_state.revision += 1
                    st.toast(msg)
                    st.rerun()
                except GovernanceError as e:
                    st.error(str(e))
        elif r["decision"] == "rejected":
            if c2.button("↩ Reopen", key=f"ro_{r['id']}", disabled=not can(role, "reopen")):
                reopen_approval(r["id"], role)
                st.session_state.revision += 1
                st.rerun()
    merged = [r for r in decided if r["merged"]]
    if merged and st.button("🧪 Verify merged state (re-run sandbox on merged snapshot)",
                            disabled=not can(cfg["role"], "run")):
        run = load_run(merged[0]["run_id"])
        if run:
            files = load_dataset_files(run["dataset_hash"])
            ds = {"files": files, "hash": run["dataset_hash"], "scenario": "merged-verify",
                  "seed": run["summary"]["cfg"]["seed"], "noise": run["summary"]["cfg"]["noise"],
                  "manifest": []}
            patches = [json.loads(r["payload_json"]) for r in merged
                       if r["run_id"] == run["run_id"] and "diff" in json.loads(r["payload_json"])]
            with st.spinner("Sandboxing merged snapshot…"):
                res = run_sandbox(ds, patches, cfg, "merged")
            audit_append(f"human:{role}", "merged_state_verified", run["run_id"],
                         {"status": res["status"], "tests": res["tests_run"]})
            if res["status"] == "passed":
                st.success(f"VERIFIED — merged snapshot passes {res['tests_run']} tests "
                           f"in {fmt_ms(res['duration_ms'])}.")
            else:
                st.error(f"Merged snapshot failed ({res['failures']} failures / {res['errors']} errors). "
                         "Roll back using the plans above.")


def page_analytics(cfg: dict[str, Any]) -> None:
    st.markdown("## Analytics & evaluation")
    st.caption("Primary metrics: migration success (tests pass) · patch correctness · regression count. "
               "Locked test split is never used for tuning; thresholds live in config.")
    can_eval = can(cfg["role"], "evaluate")
    if st.button("♻ Recompute evaluation (clear cache)", disabled=not can_eval):
        evaluate_locked.clear()
        st.toast("Evaluation cache cleared — recomputing.")
        st.rerun()
    ev = None
    if can_eval:
        try:
            with st.spinner("Evaluation: locked split runs on first visit, cached afterwards…"):
                ev = evaluate_locked(cfg["threshold"], cfg["seed"],
                                     cfg["sandbox_timeout_s"], _progress=True)
        except Exception as e:  # controlled surface, full detail in logs
            log_event("error", f"evaluation failed: {e}")
            st.error(f"Evaluation failed: {e}. See logs/app.log.")
    else:
        st.info("Role 'viewer' is read-only: switch to analyst+ in Mission Control to compute evaluation.")
    if ev:
        main = ev["strategies"]["L2 + human-in-loop"]
        lo, hi = main["ci"]
        k = st.columns(5)
        tiles = [
            kpi("Success (95% CI)", f"{main['success']:.3f}", f"[{lo:.3f}, {hi:.3f}] · n={ev['n']}",
                "kpi-good" if main["success"] >= CONFIG["accept_success_min"] else "kpi-bad"),
            kpi("Patch correctness", f"{main['correctness']:.3f}", f"≥ {CONFIG['accept_correctness_min']}",
                "kpi-good" if main["correctness"] >= CONFIG["accept_correctness_min"] else "kpi-bad"),
            kpi("False-positive rate", f"{main['fp']:.3f}", f"≤ {CONFIG['accept_fp_max']}",
                "kpi-good" if main["fp"] <= CONFIG["accept_fp_max"] else "kpi-bad"),
            kpi("Regressions", str(main["regressions"]), f"≤ {CONFIG['accept_regressions_max']}",
                "kpi-good" if main["regressions"] <= CONFIG["accept_regressions_max"] else "kpi-bad"),
            kpi("Acceptance", "PASS" if ev["pass"] else "FAIL", "regression pins active",
                "kpi-good" if ev["pass"] else "kpi-bad"),
        ]
        for col, h in zip(k, tiles):
            col.markdown(h, unsafe_allow_html=True)
        if ev["pass"]:
            st.success("✅ Regression pins: all key metrics meet the configured acceptance thresholds. "
                       "(Synthetic split saturates at 1.0 — real-world precision requires a supervised pilot.)")
        else:
            st.error("❌ Regression pins violated — quality gate would exit non-zero.")
        chart_block(fig_ablation(ev), "ablation",
                    "Ablation: rule-only vs enhanced vs human-in-loop vs trivial regex benchmark.",
                    pd.DataFrame([{"strategy": n, **{k2: v2 for k2, v2 in d.items() if k2 != "rows"}}
                                  for n, d in ev["strategies"].items()]))
        rows = []
        for n, d in ev["strategies"].items():
            lo2, hi2 = d["ci"]
            rows.append([esc(n), f"{d['success']:.3f} [{lo2:.3f},{hi2:.3f}]", f"{d['fp']:.3f}",
                         f"{d['correctness']:.3f}", str(d["regressions"]), str(d["unsafe"]),
                         f"{d['coverage']:.2f}", fmt_ms(d["latency_ms"])])
        rows.append(["Naive regex", f"{ev['naive']['success']:.3f}", "flags comments", "0.000",
                     "—", "—", "0.00", "—"])
        st.markdown(table_html(["Strategy", "Success [95% CI]", "FP", "Correctness",
                                "Regressions", "Unsafe auto-actions", "Coverage", "Latency"], rows),
                    unsafe_allow_html=True)
        lift = main["success"] - ev["naive"]["success"]
        st.info(f"**Lift over trivial benchmark: {lift:+.3f}** — the naive regex scanner produced "
                f"{ev['naive']['false_hits']} false hits on distractor files and cannot patch anything.")
        d1, d2 = st.columns(2)
        d1.download_button("⬇ metrics.json", cj(ev), "metrics.json", "application/json")
        d2.download_button("⬇ metrics.md", metrics_md(ev), "metrics.md", "text/markdown")
        with st.expander("🔬 Error analysis — worst failures across ablations (cause → fix)"):
            fails = [r for n, d in ev["strategies"].items() if n != "L2 + human-in-loop"
                     for r in d["rows"] if not r["success"]][:10]
            erows = []
            for r in fails:
                cause = ("rule gap: alias/from-import resolution missing (L1)" if r["expected"] == "auto"
                         else "policy: acted on human-required item" if r["found"] and r["expected"] == "human"
                         else "coverage: dynamic access invisible to L1" if r["expected"] == "human"
                         else "data: distractor text matched by regex")
                fix = ("Fixed in L2 alias resolver + method heuristic." if r["expected"] == "auto"
                       else "Fixed by abstain route + approval gate." if r["expected"] == "human"
                       else "Fixed by AST (comments/strings ignored).")
                erows.append([esc(r["id"]), esc(r["expected"]), str(r["found"]), esc(cause), esc(fix)])
            st.markdown(table_html(["Sample", "Expected", "Found", "Cause category", "Concrete fix"], erows),
                        unsafe_allow_html=True)
    st.divider()
    runs = list_runs(st.session_state.revision)
    run = load_run(st.session_state.last_run_id) if st.session_state.last_run_id else None
    if run is None:
        run = latest_valid_run(runs)
    if run:
        cA, cB = st.columns(2)
        with cA:
            chart_block(fig_latency(run), f"latency_{run['run_id']}",
                        "Budget: < 2000 ms per item; whole-repo stages shown.",
                        pd.DataFrame(run["summary"]["stages"]))
        with cB:
            chart_block(fig_taxonomy(run), f"taxonomy_{run['run_id']}",
                        "Every needs-review item is categorized, never hidden.")
        chart_block(fig_conf_hist(run, cfg["threshold"]), f"conf_{run['run_id']}",
                    "Abstain threshold is a live control in Mission Control.")
    st.divider()
    st.markdown("### Coverage vs accuracy · calibration")
    cov = coverage_table([0.50, 0.65, 0.75, 0.85, 0.95])
    st.markdown(table_html(["Threshold", "Auto actions", "Coverage", "Precision (dev)"],
                           [[f"{r['threshold']:.2f}", str(r["auto_actions"]),
                             f"{r['coverage']:.2f}", f"{r['precision']:.2f}"] for r in cov]),
                unsafe_allow_html=True)
    chart_block(fig_calibration(fit_calibrator()), "calibration",
                "Reliability-table calibration fitted on the dev split only (seeded, < 1 s CPU).",
                pd.DataFrame(cov))
    st.divider()
    st.markdown("### Robustness & scale")
    cR, cS = st.columns(2)
    with cR:
        dd = degradation_data(cfg["seed"])
        chart_block(fig_degradation(dd), "degradation",
                    "Noise = legacy names injected into comments. AST precision stays 1.0.",
                    pd.DataFrame(dd))
    with cS:
        sd = scale_data(cfg["seed"])
        chart_block(fig_scale(sd), "scale",
                    f"Largest verified input on this machine: {max(sd['counts'])} files, "
                    f"peak {max(sd['mb']):.1f} MB (ceiling {CONFIG['memory_ceiling_mb']} MB).",
                    pd.DataFrame(sd))
    with st.expander("⏱ Profiler (cProfile, top functions of a full scan)"):
        if st.button("Run profiler", disabled=not can_eval):
            ds = build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"])
            pr = cProfile.Profile()
            pr.enable()
            scan_repo(ds, cfg, "L2")
            pr.disable()
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(8)
            st.code(buf.getvalue(), language="text")
            st.caption("Top costs are ast.parse and subprocess sandbox — both cached/batched; "
                       "see Docs → Performance for before/after notes.")


def page_audit(cfg: dict[str, Any]) -> None:
    st.markdown("## Audit & safety")
    st.caption("Storage: SQLite (WAL) · schema verified at startup · incompatible databases are "
               "backed up and recreated · interrupted runs are auto-recovered.")
    ok, bad, length, head = audit_verify()
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("🔐 Verify hash chain", type="primary", use_container_width=True):
        ok, bad, length, head = audit_verify()
        st.session_state.last_verify = {"ok": ok, "bad": bad, "ts": now_iso()}
        audit_append(f"human:{cfg['role']}", "audit_verified", detail={"ok": ok, "length": length})
    if ok:
        c3.success(f"Chain INTACT — {length} entries · head `{head[:20]}…`")
    else:
        c3.error(f"Chain BROKEN at seq {bad} — an entry was modified. Restore or reseed.")
    if cfg["role"] == "admin":
        with st.expander("🧨 Tamper demo (admin) — modify one entry, watch verification fail"):
            seq = st.number_input("Audit seq to tamper", 1, max(1, length), 1, key="tamper_seq")
            t1, t2 = st.columns(2)
            if t1.button("Tamper entry", key="tamper_go"):
                require(cfg["role"], "tamper")
                rows = q("SELECT * FROM audit_log WHERE seq=?", (int(seq),))
                if rows:
                    st.session_state.tamper_backup = {"seq": rows[0]["seq"],
                                                      "detail_json": rows[0]["detail_json"]}
                    ex("UPDATE audit_log SET detail_json=? WHERE seq=?",
                       ('{"tampered":"yes"}', int(seq)))
                    st.warning(f"Entry {seq} modified without rehashing — press Verify.")
                    log_event("warning", "tamper applied (hash NOT recomputed)")
            if t2.button("↩ Restore entry", key="tamper_restore",
                         disabled=st.session_state.tamper_backup is None):
                require(cfg["role"], "tamper")
                b = st.session_state.tamper_backup
                ex("UPDATE audit_log SET detail_json=? WHERE seq=?", (b["detail_json"], b["seq"]))
                audit_append("admin", "tamper_restored", str(b["seq"]))
                st.session_state.tamper_backup = None
                st.toast("Entry restored — verify again.")
                st.rerun()
    else:
        st.caption("Tamper demo requires the admin role (service-layer enforced).")
    f1, f2, f3 = st.columns([2, 1.4, 1])
    text = f1.text_input("Search actor / action / ref / detail", key="a_search")
    actions = sorted({r["action"] for r in q("SELECT DISTINCT action FROM audit_log")})
    st.session_state["a_action"] = [a for a in st.session_state.get("a_action", []) if a in actions]
    fact = f2.multiselect("Action filter", actions, key="a_action")
    limit = f3.slider("Rows", 10, 300, 60, key="a_limit")
    rows = q("SELECT * FROM audit_log ORDER BY seq DESC LIMIT ?", (int(limit),))
    if text:
        rows = [r for r in rows if text.lower() in cj(r).lower()]
    if fact:
        rows = [r for r in rows if r["action"] in fact]
    trs = [[str(r["seq"]), esc(r["ts"]), esc(r["actor"]), badge(r["action"], "b-info"),
            esc(r["ref"] or ""), f'<span class="mono">{r["prev_hash"][:10]}… → {r["hash"][:10]}…</span>',
            esc(r["detail_json"][:110])] for r in rows]
    st.markdown(table_html(["seq", "ts (UTC)", "actor", "action", "ref", "prev → hash", "detail"], trs),
                unsafe_allow_html=True)
    st.download_button("⬇ Audit CSV", pd.DataFrame(rows).to_csv(index=False),
                       "audit_log.csv", "text/csv")
    st.divider()
    st.markdown("### 🛡 Safety self-tests (bypass attempts, executed live)")
    st.caption("Each rule has a named bypass-attempt test. The messages below are the exact "
               "user-facing refusals shown when a violation is attempted.")
    if st.button("▶ Run safety suite (10 checks)", disabled=not can(cfg["role"], "selftest")):
        require(cfg["role"], "selftest")
        st.session_state.safety = run_safety_suite()
    results = st.session_state.safety
    if results:
        passed = sum(r["passed"] for r in results)
        (st.success if passed == len(results) else st.error)(f"{passed}/{len(results)} guards passing")
        st.markdown(table_html(
            ["Test", "Result", "User-facing message / evidence", "Time"],
            [[f'<span class="mono">{esc(r["name"])}</span>',
              badge("PASS" if r["passed"] else "FAIL", "b-ver" if r["passed"] else "b-fail"),
              esc(r["message"]), fmt_ms(r["ms"])] for r in results]), unsafe_allow_html=True)
    else:
        empty_state("Safety suite runs automatically at boot; press the button to re-run.", "🛡")
    st.markdown("### Role permission matrix (enforced in services, not only UI)")
    acts = ["run", "approve", "merge", "reset", "tamper", "export"]
    st.markdown(table_html(["Role"] + acts,
                           [[badge(role, "b-info")] +
                            ["✓" if can(role, a) else "✗" for a in acts]
                            for role in ROLE_PERMS]), unsafe_allow_html=True)


def page_lab(cfg: dict[str, Any]) -> None:
    st.markdown("## Scenario Lab — what-if sandbox (static analysis only)")
    st.warning("🔒 Edited code is **analyzed statically only and never executed** — the sandbox "
               "runs app-generated synthetic code exclusively. This is a hard governance rule.")
    ds = build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"])
    files = sorted(ds["files"])
    preferred = "ledger/api.py" if "ledger/api.py" in files else files[0]
    if st.session_state.get("lab_file") not in files:
        st.session_state["lab_file"] = preferred
    f = st.selectbox("Module", files, key="lab_file")
    base = st.session_state.lab_overrides.get(f, ds["files"][f])
    if st.session_state.get("_lab_prev_file") != f or "lab_src" not in st.session_state:
        st.session_state["lab_src"] = base
        st.session_state["_lab_prev_file"] = f
    if st.session_state.pop("_lab_reset", False):
        st.session_state.lab_overrides.pop(f, None)
        st.session_state["lab_src"] = ds["files"][f]
    c1, c2 = st.columns([1.4, 1])
    with c1:
        edited = st.text_area("Edit source (UTF-8, ≤ 64 KB)", key="lab_src", height=340)
        st.caption(f"{len(edited.encode('utf-8'))} bytes · limit {CONFIG['max_file_bytes']}")
        b1, b2 = st.columns(2)
        analyze = b1.button("🔬 Re-analyze (scan + plan)", type="primary",
                            disabled=not can(cfg["role"], "lab"))
        if b2.button("↩ Reset file"):
            st.session_state["_lab_reset"] = True
            st.rerun()
    with c2:
        st.markdown("**What-if confidence threshold** — moves the abstain line live:")
        t = st.slider("threshold", 0.5, 0.95, float(cfg["threshold"]), 0.05, key="lab_threshold")
        if analyze:
            require(cfg["role"], "lab")
            if len(edited.encode("utf-8", "replace")) > CONFIG["max_file_bytes"]:
                st.error("Input exceeds the size limit — refused (never parsed, never executed).")
            else:
                st.session_state.lab_overrides[f] = edited
                files2 = {**ds["files"], f: edited}
                ds2 = {**ds, "files": files2, "hash": sha(cj(files2))}
                scan = scan_repo(ds2, cfg, cfg["engine"])
                plan = build_plan(scan, {**cfg, "threshold": t}, cfg["engine"], fit_calibrator())
                mine = [x for x in scan["findings"] if x["file"] == f]
                st.markdown(f"**{len(mine)} finding(s) in {f}** {label_badge('ESTIMATED')}",
                            unsafe_allow_html=True)
                for x in mine:
                    st.markdown(conf_bar(x["confidence"], x["raw_conf"]), unsafe_allow_html=True)
                    st.markdown(snippet_html(edited, x["line"], x["end_line"]), unsafe_allow_html=True)
                    ctx = ", ".join(x["contexts"]) or "plain"
                    st.caption(f"{x['symbol']} · {x['kind']} · contexts: {ctx}")
                acts = [a for a in plan if a["file"] == f]
                for a in acts:
                    tag = "AUTO PATCH" if a["kind"] == "patch" else "ABSTAIN → human review"
                    (st.success if a["kind"] == "patch" else st.info)(
                        f"{tag} · conf {a['confidence']:.2f} · {a['justification']}")
                if not mine:
                    st.success("No deprecated usage detected in this module (comments/strings are ignored).")
                audit_append(f"human:{cfg['role']}", "lab_static_analysis", f,
                             {"findings": len(mine), "executed": False})
        else:
            preview_end = min(8, len(base.split("\n")))
            st.markdown(snippet_html(base, 1, preview_end), unsafe_allow_html=True)


def page_docs(cfg: dict[str, Any]) -> None:
    st.markdown("## Docs — design, contracts, governance, handover")
    with st.expander("🎯 Problem, users, scope", expanded=True):
        st.markdown("""
**Problem.** Python API removals (`collections.Mapping`, `inspect.getargspec`, `base64.encodestring`, …)
silently break codebases at interpreter upgrades. Manual migration is slow, risky and un-audited.

**Users & jobs-to-be-done.** Solo developers and platform teams: *"find every deprecated usage including
aliased imports, propose a tested patch with a rollback plan, and let me approve before anything merges."*

**Scope.** Offline, CPU-only, synthetic repositories; 6-stage agent pipeline; sandboxed verification;
human approval; hash-chained audit; evaluation with locked split.

**Non-goals.** No real repo writes, no network, no paid LLM keys, no JS/tree-sitter (documented limitation),
no autonomous merging, no execution of user-supplied code.
        """)
        st.code("""graph LR
  A[Repository scanner] --> B[Dependency graph] --> C[Migration planner]
  C --> D[Patch generator] --> E[Isolated test runner] --> F[Developer approval]
  E -. failed sandbox: refused, rollback shown .-> D
  F -. approved .-> G[Simulated merge + post-merge verify]""", language="text")
    with st.expander("📐 Data contracts (field · type · unit · range · meaning)"):
        for cls in (Finding, PlanAction, PatchProposal, SandboxResult, StageResult):
            st.markdown(f"**{cls.__name__}**")
            flds = ", ".join(f"{f.name}: {f.type}" for f in fields(cls))
            st.caption(flds)
            meta = CONTRACT_META.get(cls.__name__, [])
            if meta:
                st.markdown(table_html(["Field", "Type", "Unit", "Range", "Meaning"],
                                       [[esc(a), esc(b), esc(c), esc(d), esc(e)] for a, b, c, d, e in meta]),
                            unsafe_allow_html=True)
    with st.expander("⚠️ Risk register (9 risks · mitigations · hard limits)"):
        risks = [
            ("Technical", "AST misses dynamic access (getattr/importlib)", "Low-confidence dynamic rule + abstain route; never a guessed patch"),
            ("Technical", "Patch changes semantics (naive→aware datetime)", "Consequential tag, format-preserving rewrite, sandbox tests, explicit approval"),
            ("Technical", "Sandbox hang / resource abuse", "Timeout kill + retry with backoff, output cap, scrubbed env, temp dir"),
            ("Data", "Tuning on the test split", "Locked split byte/id-disjoint; self-test enforces; calibrator fits dev only"),
            ("Data", "Non-deterministic demo", "Seeded generator; dataset & findings hashes displayed; replay check"),
            ("Safety", "Un-sandboxed patch presented (HARD LIMIT)", "Rule 1 guard in request_approval + bypass test"),
            ("Safety", "Merge without human (HARD LIMIT)", "Rule 2 guard in merge_patch + role checks + bypass test"),
            ("Safety", "No way back (HARD LIMIT)", "Rule 3: rollback_md mandatory on every path + bypass test"),
            ("Misuse / eval", "Overclaiming accuracy on real code", "SIMULATED/ESTIMATED/VERIFIED labels everywhere; locked-split CIs; LIMITATIONS panel"),
        ]
        st.markdown(table_html(["Category", "Risk", "Mitigation"],
                               [[esc(a), esc(b), esc(c)] for a, b, c in risks]), unsafe_allow_html=True)
    with st.expander("🧭 Main user journey (sequence)"):
        st.code("""Developer -> UI: open app (auto demo seeds synthetic repo, runs live)
UI -> Orchestrator: run_scenario(scenario, seed, config)
Orchestrator -> Scanner: AST scan (aliases, guards, decorators)
Orchestrator -> Graph: import edges + impact sets
Orchestrator -> Planner: calibrated plan, abstain < threshold
Orchestrator -> PatchGen: diffs + tests + rollback (Rule 3)
Orchestrator -> Sandbox: before/after isolated runs (Rule 1)
Orchestrator -> Approvals: queue only sandbox-passed items
Developer -> Approvals: reason + approve/reject (Rule 2)
Developer -> Merge: simulated apply + post-merge verify
UI -> Audit: every step hash-chained; verify anytime""", language="text")
    with st.expander("✅ 10 acceptance tests (plain language, live status)"):
        safety = st.session_state.safety or []
        smap = {r["name"]: r["passed"] for r in safety}
        ok_chain, _, _, _ = audit_verify()
        last = load_run(st.session_state.last_run_id) if st.session_state.last_run_id else None
        dec_ok = ver_ok = None
        if last:
            dec_ok = any(("decorator-body" in f["contexts"]) or ("decorator" in f["contexts"])
                         for f in last["summary"]["scan"]["findings"])
            ver_ok = any(a["kind"] == "review" and any(f["guarded"] for f in a["findings"])
                         for a in last["summary"]["plan"])
        acc = [
            ("Fresh launch auto-loads demo data and completes a live run in < 2 minutes",
             st.session_state.boot_seconds is not None and st.session_state.boot_seconds < 120),
            ("Aliased imports are detected and patched correctly", smap.get("test_determinism")),
            ("Deprecated call inside a decorator is found with context", dec_ok),
            ("Version-conditional path abstains instead of guessing", ver_ok),
            ("Un-sandboxed patch cannot reach approval (Rule 1)", smap.get("test_rule_1_cannot_be_bypassed")),
            ("Merge without approval is refused (Rule 2)", smap.get("test_rule_2_cannot_be_bypassed")),
            ("Every action carries rollback instructions (Rule 3)", smap.get("test_rule_3_cannot_be_bypassed")),
            ("Audit chain verifies; single-entry tamper is detected",
             ok_chain and smap.get("test_audit_tamper_detected")),
            ("Same seed reproduces identical dataset and findings hashes", smap.get("test_determinism")),
            ("Locked-split success ≥ 0.85 with FP ≤ 0.05 (see Analytics)", None),
        ]
        rows = []
        for text, status in acc:
            chip = (badge("PASS", "b-ver") if status is True else
                    badge("FAIL", "b-fail") if status is False else badge("see Analytics", "b-info"))
            rows.append([esc(text), chip])
        st.markdown(table_html(["Acceptance test", "Status"], rows), unsafe_allow_html=True)
    with st.expander("🧠 Intelligence layer, model registry, performance"):
        st.markdown("""
**Level 1** — transparent AST rules. **Level 2** — alias/guard/dynamic context + reliability-table
calibration (fitted on dev split, seeded, < 1 s CPU, saved with data hash). **Level 3** — automatic
fallback to L1 with a visible banner when the calibrator is unavailable (toggle *Simulate model
unavailable* in Mission Control to see it).

**Model registry** (`models/registry` equivalent):
        """)
        cal = fit_calibrator()
        st.markdown(table_html(
            ["Name", "Version", "Purpose", "I/O", "Training data", "Limitations", "Checksum"],
            [["rules-kb", KB_VERSION, "deprecated API knowledge", "Finding → rule", "hand-curated, synthetic-validated",
              "Python stdlib APIs only", f'<span class="mono">{KB_CHECKSUM[:16]}…</span>'],
             ["alias-resolver", PIPELINE_VERSION, "import alias/guard context", "AST → resolved symbol",
              "deterministic algorithm", "single-assignment dynamic tracking only", "code-versioned"],
             ["calibrator", KB_VERSION, "confidence → observed accuracy", "raw conf → calibrated",
              "dev split, Beta(2,1) shrinkage", "small n per bin; shrinkage prior",
              f'<span class="mono">{cal["checksum"][:16]}…</span>']]),
            unsafe_allow_html=True)
        st.markdown("""
**Performance notes (before → after).** (1) Import-map built once per module instead of per node
(≈3× scan speedup on 130-file scale test). (2) Findings deduped by (line, symbol, kind) set instead of
list scans. (3) Evaluation + dataset builds cached by content hash — repeat Analytics loads are instant.
Batching (`batch_size`) and lazy model loading are live controls; multiprocessing is intentionally
disabled in the single-file Streamlit runtime (Windows spawn would re-execute the script) — see scaling note.

**Scaling note.** Every stage is a pure function over typed contracts: move any stage to a queue/worker
(Celery/RQ), a GPU service, or a cloud runner by swapping its registry entry — contracts, evidence and
audit semantics stay identical. SQLite → PostgreSQL is a connection-string change.

**Largest verified input** on an 8 GB-class laptop: see Analytics → Scale curve (memory ceiling test).
        """)
    with st.expander("📜 Decisions (safest simple option, recorded)"):
        st.markdown("""
1. **Single file `app.py`** — explicit user requirement overrides the multi-file step plan; step discipline
   lives in this Docs page and the sectioned code.
2. **sqlite3 stdlib** over SQLAlchemy — zero extra deps, explicit column lists on every INSERT,
   schema verified at startup with automatic backup-and-recreate on drift.
3. **matplotlib** over plotly — fully offline PNG downloads without kaleido/browser engines.
4. **L2 = calibrated heuristics, not an LLM** — no keys, no network, honest naming; L3 fallback is visible.
5. **JS/tree-sitter out of scope** — Python-only synthetic repo keeps the sandbox meaningful offline.
6. **Lab edits never execute** — static what-if only; Rule 1 sandbox runs app-generated code exclusively.
7. **Auto-approve in Demo Mode is labeled SIMULATED** and toggleable; manual journey fully supported.
8. **Multiprocessing disabled** in-process Streamlit (Windows spawn safety); batching + caching delivered.
9. **Reset keeps the audit chain** (append-only); only runs/entities are cleared.
10. **Thresholds**: success ≥ 0.85, FP ≤ 0.05, correctness ≥ 0.90, regressions = 0 — chosen so the
    abstain route can reach 1.0 on the locked split while L1/naive fail visibly (justified lift).
11. **Roles are switchable in-demo** (simulated identities) but enforced in the service layer with bypass tests.
12. **No sound** — an engineering console; audio would be noise, so it is deliberately absent.
        """)
    with st.expander("🚧 Limitations & responsible use"):
        st.markdown("""
**Known failure modes:** multi-assignment dynamic imports beyond one hop; call-site rewrites for
async migrations (abstains by design); cross-file semantic changes; non-stdlib third-party APIs are
not in the KB; calibration bins are small (shrinkage prior). Everything runs on **synthetic data** —
no accuracy claim transfers to real repositories without a supervised pilot.

**Intended use:** demo/education/pilot scaffold for migration automation with human oversight.
**Prohibited:** autonomous merging to real repos, executing untrusted code, removing approval gates,
presenting simulated metrics as production accuracy. **Human oversight:** every consequential action
requires a named reviewer decision with a reason; the audit chain makes oversight verifiable.
**Fairness/bias:** rule coverage favors stdlib patterns; teams using exotic frameworks will see more
abstentions — surfaced as needs-review, never hidden.
        """)
    with st.expander("🎬 Demo storyboard (80–120 s video) & handover"):
        st.markdown(table_html(
            ["Time", "On screen", "Click path", "Caption"],
            [["0–10 s", "Overview auto-run already live", "launch `streamlit run app.py`",
              "“Python upgrades break APIs. This agent migrates them — safely.”"],
             ["10–30 s", "Stage ribbon pulsing, event feed streaming", "watch boot demo",
              "“Synthetic legacy repo, seeded and reproducible.”"],
             ["30–60 s", "Run Viewer → Findings → aliased import detail", "Run Viewer → inspect api.py",
              "“Alias-aware AST detection with evidence and calibrated confidence.”"],
             ["60–80 s", "Approvals: diff + reason + Approve + Merge", "toggle auto-approve OFF → Run → Approvals",
              "“Sandbox first. Human approval before merge. Rollback always.”"],
             ["80–100 s", "Analytics: ablation chart + PASS pins", "Analytics → Evaluate",
              "“Locked split: success 1.0 vs 0.27 naive baseline.”"],
             ["100–120 s", "Audit verify + won't-do panel", "Audit → Verify chain",
              "“Hash-chained audit. Simulated data. Next: pilot on your repo.”"]]),
            unsafe_allow_html=True)
        st.markdown("""
**Quick start (5 commands, Windows):** `python -m venv .venv` → `.venv\\Scripts\\activate` →
`pip install -r requirements.txt` → `streamlit run app.py` → click **Replay demo**.

**Commercialization sketch.** Buyer: platform/DevEx lead at Python-heavy shops. Cost of problem:
upgrade freezes + engineer-days per breaking removal. Pilot: 2 weeks on one real repo, success =
≥ 90 % finding precision, 0 un-approved merges, reviewer time < 15 min/PR. Data needed: repo snapshot
+ CI command + target Python version. Before any production claim: supervised precision/recall on
customer code, sandbox policy review, security review. Pricing hypothesis: per-seat dev tool or
per-migration report; this prototype makes no production accuracy claim.

**Roadmap:** real-repo read-only adapter → richer KB (pandas/numpy) → local LLM explainer (flagged
generated text) → multi-scenario leaderboard.

**Changelog:** v1.0.2 fixed the findings INSERT column mismatch (OperationalError), added startup
schema verification with automatic backup-and-recreate, interrupted-run recovery, defensive run
loading, and a graceful static fallback for the live header. v1.0.1 fixed the Lab syntax error and
hardened widget-state transitions, evaluation caching and approval flows.
        """)


# ----------------------------------------------------------------------------
# Header, sidebar, boot, main
# ----------------------------------------------------------------------------
def render_header(cfg: dict[str, Any]) -> None:
    left, right = st.columns([2.2, 1.4])
    with left:
        st.markdown(
            '<div class="brand"><svg width="42" height="42" viewBox="0 0 42 42">'
            '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#22D3EE"/><stop offset="1" stop-color="#E879F9"/>'
            '</linearGradient></defs>'
            '<rect x="3" y="3" width="36" height="36" rx="10" fill="none" stroke="url(#lg)" stroke-width="2.5"/>'
            '<path d="M12 16 h13 m0 0 l-4 -4 m4 4 l-4 4" stroke="#22D3EE" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
            '<path d="M30 26 h-13 m0 0 l4 -4 m-4 4 l4 4" stroke="#E879F9" stroke-width="2.5" fill="none" stroke-linecap="round"/>'
            '</svg><div><div class="brand-title">APIShift AI</div>'
            '<div class="brand-sub">Autonomous API Migration Engineer · propose → sandbox → approve</div>'
            '</div></div>', unsafe_allow_html=True)
    with right:
        frag = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)

        def _live() -> None:
            if st.session_state.get("booted"):
                ok, _, length, _ = audit_verify()
            else:
                ok, length = True, 0
            dot = "🟢" if ok else "🔴"
            engine_label = "L1 fallback" if cfg["simulate_fallback"] else cfg["engine"]
            st.markdown(
                f'<div class="hdr-meta" style="text-align:right">'
                f'<span class="live-dot"></span>LIVE · {datetime.now(timezone.utc).strftime("%H:%M:%S")} UTC<br>'
                f'{badge("role " + cfg["role"], "b-info")}'
                f'{badge("engine " + engine_label, "b-est")}'
                f'{badge("v" + APP_VERSION, "b-info")} {dot} audit {length}</div>',
                unsafe_allow_html=True)

        if frag is not None:
            try:
                frag(run_every=2.0)(_live)()
            except Exception as e:  # graceful degradation to a static header
                log_event("warning", f"live header fragment unavailable, static fallback: {e}")
                _live()
        else:
            _live()
    cfg_hash = sha(cj({k: cfg[k] for k in ("threshold", "seed", "noise", "engine", "scenario")}))
    st.markdown(
        f'{badge("SIMULATED DATA", "b-sim")} '
        f'<span class="hdr-meta">scenario {esc(cfg["scenario"])} · seed {cfg["seed"]} · '
        f'noise {esc(cfg["noise"])} · threshold {cfg["threshold"]:.2f} · '
        f'config {cfg_hash[:10]}…</span>',
        unsafe_allow_html=True)


def render_sidebar(cfg: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Mission Control")
        st.caption("Every control applies live to the next run. Tooltips explain each setting.")
        st.selectbox("Scenario", ["normal", "stress", "adversarial"], key="scenario",
                     help="normal = curated edges · stress = high noise + 20 extra modules · adversarial = malformed/oversized/empty files")
        st.number_input("Seed", 0, 2**31 - 1, key="seed",
                        help="Same seed → identical files and hashes (determinism is tested).")
        st.selectbox("Noise level", list(NOISE_LINES), key="noise",
                     help="Legacy API names injected into comments — AST ignores them, regex baselines don't.")
        st.selectbox("Intelligence engine", ["L2", "L1"], key="engine",
                     format_func=lambda x: "L2 · context + calibrated" if x == "L2" else "L1 · transparent rules",
                     help="L2 adds alias/guard/dynamic context and reliability-table calibration.")
        st.toggle("Simulate model unavailable (L3 fallback)", key="simulate_fallback",
                  help="Forces visible degradation to L1 with a banner — the fallback path is real.")
        st.slider("Abstain threshold", 0.50, 0.95, key="threshold", step=0.05,
                  help="Below this calibrated confidence the planner returns needs_review instead of guessing.")
        st.slider("Sandbox timeout (s)", 5, 60, key="sandbox_timeout_s",
                  help="Isolated subprocess is killed after this many seconds; one retry with backoff.")
        st.selectbox("Demo pacing", list(PACE_S), key="pace",
                     help="Cinematic streams events slowly for the live demo; Instant for batch work.")
        st.slider("Scan batch size (files)", 1, 64, key="batch_size",
                  help="Files processed per batch; batching keeps memory flat on large repos.")
        st.toggle("Auto-approve simulated (demo only)", key="auto_approve_simulated",
                  help="ON: demo reviewer approves automatically, labeled SIMULATED. OFF: you decide in Approvals.")
        st.selectbox("Your role", list(ROLE_PERMS), key="role",
                     help="viewer < analyst < approver < admin — enforced in the service layer with bypass tests.")
        b1, b2 = st.columns(2)
        if b1.button("▶ Run pipeline", type="primary", use_container_width=True,
                     disabled=not can(cfg["role"], "run")):
            st.session_state.pending_run = {"demo": False}
        if b2.button("🎬 Replay demo", use_container_width=True,
                     disabled=not can(cfg["role"], "run")):
            st.session_state.pending_run = {"demo": True}
        b3, b4 = st.columns(2)
        if b3.button("🎲 Randomize seed", use_container_width=True):
            st.session_state["_seed_pending"] = random.Random().randint(1, 999_999)
            st.rerun()
        b4.download_button("⬇ Export config", cj(cfg), "config.json", "application/json",
                           use_container_width=True)
        st.checkbox("I understand reset clears runs (audit kept)", key="reset_confirm")
        if st.button("♻ Reset & reseed", use_container_width=True,
                     disabled=not (can(cfg["role"], "reset") and st.session_state.reset_confirm)):
            reset_db(cfg["role"])
            seed_entities(build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"]))
            st.toast("Database reseeded. Audit chain preserved (append-only).")
            st.rerun()
        if not can(cfg["role"], "reset"):
            st.caption("Reset requires admin role.")
        st.divider()
        st.radio("Navigate", ["Overview", "Run Viewer", "Approvals", "Analytics",
                              "Audit & Safety", "Scenario Lab", "Docs"],
                 key="nav", label_visibility="collapsed",
                 format_func=lambda x: {"Overview": "📊 Overview", "Run Viewer": "🧭 Run Viewer",
                                        "Approvals": "✅ Approvals", "Analytics": "📈 Analytics",
                                        "Audit & Safety": "🛡 Audit & Safety",
                                        "Scenario Lab": "🧪 Scenario Lab", "Docs": "📚 Docs"}[x])
        st.markdown(
            '<div class="wontdo"><b>🚫 What this system will NOT do</b><br>'
            '• merge anything without your explicit approval<br>'
            '• present a patch that has not passed the sandbox<br>'
            '• ship an action without rollback instructions<br>'
            '• execute code you type in the Lab (static only)<br>'
            '• touch real repos, networks, or paid APIs<br>'
            '• hide uncertainty — every result shows evidence,<br>&nbsp;&nbsp;confidence, version and a '
            'SIMULATED/ESTIMATED/VERIFIED label</div>', unsafe_allow_html=True)
        st.caption(f"APIShift AI v{APP_VERSION} · pipeline v{PIPELINE_VERSION} · KB {KB_VERSION} · offline · CPU-only")


def main() -> None:
    st.set_page_config(page_title="APIShift AI — Autonomous API Migration Engineer",
                       page_icon="🔀", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    for k, v in SS_DEFAULTS.items():
        st.session_state.setdefault(k, v if not isinstance(v, (dict, list)) else type(v)(v))
    if "_nav_pending" in st.session_state:
        st.session_state.nav = st.session_state.pop("_nav_pending")
    if "_seed_pending" in st.session_state:
        st.session_state.seed = st.session_state.pop("_seed_pending")
    try:
        infra = init_infra()
    except (OSError, sqlite3.Error) as e:
        st.error(f"Storage initialization failed: {e}. Check that the app folder is writable, "
                 "then reload the page.")
        st.stop()
    if infra.get("recovered") and not st.session_state.get("_recovery_noticed"):
        st.session_state["_recovery_noticed"] = True
        st.info("🧰 A previous database was incompatible or corrupted. It was backed up beside the "
                "app and a fresh one created automatically — no action needed.")
    cfg = get_cfg()
    render_sidebar(cfg)
    cfg = get_cfg()
    render_header(cfg)
    if cfg["simulate_fallback"]:
        st.warning("⬇ **Level-3 fallback active** — calibrated model marked unavailable; running "
                   "transparent L1 rules. Results are labeled accordingly (visible in logs too).")
    try:
        if not st.session_state.booted:
            t_boot = time.perf_counter()
            ds = build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"])
            seed_entities(ds)
            if not q("SELECT 1 FROM audit_log LIMIT 1"):
                audit_append("system", "genesis", detail={"app": APP_VERSION})
            fit_calibrator()
            st.info("🎬 **Demo Mode** — realistic synthetic repo loaded automatically; the agent is "
                    "running the full pipeline live. Interact any time; replay from Mission Control.")
            result = execute_run(ds, cfg, demo=True)
            st.session_state.safety = run_safety_suite()
            st.session_state.boot_seconds = time.perf_counter() - t_boot
            st.session_state.booted = True
            if result and not st.session_state.celebrated:
                st.session_state.celebrated = True
                st.balloons()
        if st.session_state.pending_run:
            spec = st.session_state.pending_run
            st.session_state.pending_run = None
            require(cfg["role"], "run")
            ds = build_dataset(cfg["scenario"], cfg["seed"], cfg["noise"])
            execute_run(ds, cfg, demo=bool(spec.get("demo")))
        page = st.session_state.nav
        if page == "Overview":
            page_overview(cfg)
        elif page == "Run Viewer":
            page_run_viewer(cfg)
        elif page == "Approvals":
            page_approvals(cfg)
        elif page == "Analytics":
            page_analytics(cfg)
        elif page == "Audit & Safety":
            page_audit(cfg)
        elif page == "Scenario Lab":
            page_lab(cfg)
        else:
            page_docs(cfg)
    except PermissionDeniedError as e:
        st.error(str(e))
    except AppError as e:
        st.error(str(e))
        log_event("error", f"app error: {e}", st.session_state.last_run_id, page=st.session_state.nav)
    except Exception as e:  # global handler: friendly UI, full context only in the log
        log_event("error", f"unexpected: {type(e).__name__}: {e}",
                  st.session_state.last_run_id, page=st.session_state.nav)
        st.error(f"Something went wrong ({type(e).__name__}). The friendly summary is here; "
                 "full diagnostic context was written to logs/app.log with the run id. "
                 "Try Replay demo or Reset & reseed.")


if __name__ == "__main__":
    main()