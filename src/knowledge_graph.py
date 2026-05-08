"""
Company knowledge graph — the core data product.

Sumble's product description: "building a knowledge graph from web data
with a first focus on data for go-to-market teams... identify things like
org structure, tech stack, and key projects."

This module builds that graph in PostgreSQL using a simple but effective
schema: companies (nodes) + relationships (edges) + signals (attributes).

Why PostgreSQL for the graph (not Neo4j):
- Sumble uses PostgreSQL — the graph is shallow (1-2 hops: parent → child)
- Recursive CTEs handle parent-subsidiary traversal cleanly
- No separate graph DB infra needed
- JOIN-friendly for downstream analytics in DuckDB

Interview talking point:
  "The knowledge graph is stored in Postgres with an adjacency list for
   relationships. Parent-subsidiary resolution uses recursive CTEs —
   'Google → Alphabet', 'Instagram → Meta', 'GitHub → Microsoft'.
   We populate it by triangulating job post data + SERP results."
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import psycopg2
import psycopg2.extras

from config import get_settings, setup_logging

logger = setup_logging("knowledge_graph")
settings = get_settings()

# ── Schema ────────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kg_companies (
    id                  SERIAL PRIMARY KEY,
    canonical_name      TEXT UNIQUE NOT NULL,
    domain              TEXT,
    hq_location         TEXT,
    employee_signal     TEXT,      -- "startup" | "mid" | "large"
    serp_validated      BOOLEAN DEFAULT FALSE,
    created_at          TIMESTAMPTZ DEFAULT NOW(),
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);

-- Adjacency list for org hierarchy
CREATE TABLE IF NOT EXISTS kg_relationships (
    id              SERIAL PRIMARY KEY,
    parent_company  TEXT NOT NULL REFERENCES kg_companies(canonical_name) ON DELETE CASCADE,
    child_company   TEXT NOT NULL REFERENCES kg_companies(canonical_name) ON DELETE CASCADE,
    relationship    TEXT NOT NULL,   -- "subsidiary" | "acquired" | "division"
    confidence      FLOAT DEFAULT 1.0,
    source          TEXT,            -- "serp" | "manual" | "llm"
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (parent_company, child_company, relationship)
);

-- Tech stack signals per company (denormalized for fast reads)
CREATE TABLE IF NOT EXISTS kg_tech_signals (
    id              SERIAL PRIMARY KEY,
    company         TEXT NOT NULL REFERENCES kg_companies(canonical_name) ON DELETE CASCADE,
    tech            TEXT NOT NULL,
    category        TEXT,
    mention_count   INTEGER DEFAULT 1,
    first_seen      DATE,
    last_seen       DATE,
    UNIQUE (company, tech)
);

-- Key project signals: "GenAI initiative", "cloud migration", "k8s migration"
CREATE TABLE IF NOT EXISTS kg_project_signals (
    id              SERIAL PRIMARY KEY,
    company         TEXT NOT NULL REFERENCES kg_companies(canonical_name) ON DELETE CASCADE,
    signal_type     TEXT NOT NULL,   -- "genai_initiative" | "cloud_migration" | "k8s_migration"
    evidence        TEXT,            -- excerpt from job description
    confidence      FLOAT,
    detected_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kg_tech_company ON kg_tech_signals(company);
CREATE INDEX IF NOT EXISTS idx_kg_rel_parent ON kg_relationships(parent_company);
CREATE INDEX IF NOT EXISTS idx_kg_rel_child ON kg_relationships(child_company);
CREATE INDEX IF NOT EXISTS idx_kg_proj_company ON kg_project_signals(company);
"""

# ── Project signal detection patterns ────────────────────────────────────────
# Sumble specifically calls out "GenAI initiatives, cloud migrations" in their JD

import re

_PROJECT_SIGNALS: list[tuple[str, re.Pattern]] = [
    ("genai_initiative", re.compile(
        r"\b(llm|large language model|generative ai|gen ?ai|gpt|chatgpt|ai agent|rag|vector db|embedding model)\b",
        re.IGNORECASE,
    )),
    ("cloud_migration", re.compile(
        r"\b(cloud migration|migrat\w+ to (aws|gcp|azure)|lift.and.shift|cloud.first|moving to cloud)\b",
        re.IGNORECASE,
    )),
    ("k8s_migration", re.compile(
        r"\b(kubernetes|k8s|containeriz|migrat\w+ to (k8s|kubernetes|eks|gke|aks))\b",
        re.IGNORECASE,
    )),
    ("data_platform_build", re.compile(
        r"\b(data platform|data mesh|data lakehouse|modern data stack|data infrastructure)\b",
        re.IGNORECASE,
    )),
    ("ml_platform_build", re.compile(
        r"\b(ml platform|mlops|feature store|model registry|ml infrastructure)\b",
        re.IGNORECASE,
    )),
    ("scaling_initiative", re.compile(
        r"\b(scaling|hypergrowth|series [b-e]|ipo|rapid growth|10x)\b",
        re.IGNORECASE,
    )),
]


@dataclass
class CompanyNode:
    canonical_name: str
    domain: str = ""
    hq_location: str = ""
    employee_signal: str = "unknown"
    serp_validated: bool = False
    parent: Optional[str] = None
    subsidiaries: list[str] = field(default_factory=list)
    tech_stack: list[dict] = field(default_factory=list)   # [{name, category, count}]
    project_signals: list[str] = field(default_factory=list)


class KnowledgeGraph:
    """
    Builds and queries the company knowledge graph stored in PostgreSQL.

    The graph structure:
        Alphabet
          └── Google          (subsidiary)
                └── DeepMind  (subsidiary)
        Meta
          ├── Instagram       (acquired)
          └── WhatsApp        (acquired)
        Microsoft
          └── GitHub          (acquired)
          └── LinkedIn        (acquired)
    """

    def __init__(self) -> None:
        self._conn: Optional[psycopg2.extensions.connection] = None
        self._connect()

    def _connect(self) -> None:
        try:
            self._conn = psycopg2.connect(settings.supabase_url)
            self._init_schema()
            logger.info("Knowledge graph DB connected")
        except psycopg2.Error as e:
            logger.warning("KG DB unavailable", extra={"error": str(e)})
            self._conn = None

    def _init_schema(self) -> None:
        if not self._conn:
            return
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA_SQL)
        self._conn.commit()

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert_company(self, node: CompanyNode) -> None:
        if not self._conn:
            return
        try:
            with self._conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO kg_companies
                        (canonical_name, domain, hq_location, employee_signal, serp_validated, updated_at)
                    VALUES (%s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (canonical_name) DO UPDATE SET
                        domain = EXCLUDED.domain,
                        hq_location = COALESCE(EXCLUDED.hq_location, kg_companies.hq_location),
                        employee_signal = EXCLUDED.employee_signal,
                        serp_validated = EXCLUDED.serp_validated,
                        updated_at = NOW()
                """, (
                    node.canonical_name, node.domain,
                    node.hq_location, node.employee_signal, node.serp_validated,
                ))
            self._conn.commit()
        except psycopg2.Error as e:
            logger.error("KG upsert_company failed", extra={"error": str(e)})
            self._conn.rollback()

    def add_relationship(
        self,
        parent: str,
        child: str,
        relationship: str = "subsidiary",
        confidence: float = 1.0,
        source: str = "serp",
    ) -> None:
        """Add a parent→child relationship edge."""
        if not self._conn:
            return
        # Ensure both nodes exist before adding edge
        for name in (parent, child):
            self.upsert_company(CompanyNode(canonical_name=name))

        try:
            with self._conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO kg_relationships
                        (parent_company, child_company, relationship, confidence, source)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (parent_company, child_company, relationship) DO UPDATE SET
                        confidence = GREATEST(kg_relationships.confidence, EXCLUDED.confidence),
                        source = EXCLUDED.source
                """, (parent, child, relationship, confidence, source))
            self._conn.commit()
        except psycopg2.Error as e:
            logger.error("KG add_relationship failed", extra={"error": str(e)})
            self._conn.rollback()

    def upsert_tech_signal(
        self, company: str, tech: str, category: str, date_str: str
    ) -> None:
        if not self._conn:
            return
        try:
            with self._conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO kg_tech_signals (company, tech, category, mention_count, first_seen, last_seen)
                    VALUES (%s, %s, %s, 1, %s, %s)
                    ON CONFLICT (company, tech) DO UPDATE SET
                        mention_count = kg_tech_signals.mention_count + 1,
                        last_seen = EXCLUDED.last_seen
                """, (company, tech, category, date_str, date_str))
            self._conn.commit()
        except psycopg2.Error as e:
            logger.debug("KG tech signal failed", extra={"error": str(e)})
            self._conn.rollback()

    def detect_and_store_project_signals(
        self, company: str, description: str
    ) -> list[str]:
        """
        Detect initiative signals from job description text and persist them.
        Returns list of detected signal types.
        """
        detected = []
        for signal_type, pattern in _PROJECT_SIGNALS:
            m = pattern.search(description)
            if m:
                evidence = description[max(0, m.start() - 50): m.end() + 50].strip()
                detected.append(signal_type)
                if self._conn:
                    try:
                        with self._conn.cursor() as cur:
                            cur.execute("""
                                INSERT INTO kg_project_signals
                                    (company, signal_type, evidence, confidence)
                                VALUES (%s, %s, %s, %s)
                                ON CONFLICT DO NOTHING
                            """, (company, signal_type, evidence[:500], 0.8))
                        self._conn.commit()
                    except psycopg2.Error:
                        self._conn.rollback()
        return detected

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_company(self, canonical_name: str) -> Optional[dict]:
        if not self._conn:
            return None
        with self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("SELECT * FROM kg_companies WHERE canonical_name = %s", (canonical_name,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_subsidiaries(self, parent: str) -> list[str]:
        """Return direct children of a parent company."""
        if not self._conn:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT child_company FROM kg_relationships WHERE parent_company = %s",
                (parent,)
            )
            return [r[0] for r in cur.fetchall()]

    def get_full_hierarchy(self, root: str) -> dict:
        """
        Recursive CTE to fetch full org tree.
        e.g., get_full_hierarchy("Alphabet") → {Google: [DeepMind, ...], ...}
        """
        if not self._conn:
            return {}
        with self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("""
                WITH RECURSIVE hierarchy AS (
                    SELECT parent_company, child_company, relationship, 1 AS depth
                    FROM kg_relationships
                    WHERE parent_company = %s
                    UNION ALL
                    SELECT r.parent_company, r.child_company, r.relationship, h.depth + 1
                    FROM kg_relationships r
                    JOIN hierarchy h ON r.parent_company = h.child_company
                    WHERE h.depth < 5
                )
                SELECT * FROM hierarchy ORDER BY depth
            """, (root,))
            rows = cur.fetchall()

        tree: dict = {root: {}}
        for row in rows:
            parent, child = row["parent_company"], row["child_company"]
            if parent not in tree:
                tree[parent] = {}
            tree[parent][child] = {}
        return tree

    def get_company_tech_stack(self, company: str, top_n: int = 20) -> list[dict]:
        if not self._conn:
            return []
        with self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute("""
                SELECT tech, category, mention_count, last_seen
                FROM kg_tech_signals
                WHERE company = %s
                ORDER BY mention_count DESC
                LIMIT %s
            """, (company, top_n))
            return [dict(r) for r in cur.fetchall()]

    def get_active_initiatives(self, company: str) -> list[str]:
        """Return detected project signal types for a company."""
        if not self._conn:
            return []
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT signal_type FROM kg_project_signals WHERE company = %s",
                (company,)
            )
            return [r[0] for r in cur.fetchall()]

    def summary_stats(self) -> dict:
        if not self._conn:
            return {}
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM kg_companies")
            companies = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM kg_relationships")
            relationships = cur.fetchone()[0]
            cur.execute("SELECT COUNT(DISTINCT company) FROM kg_tech_signals")
            companies_with_tech = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM kg_project_signals")
            project_signals = cur.fetchone()[0]
        return {
            "companies": companies,
            "relationships": relationships,
            "companies_with_tech": companies_with_tech,
            "project_signals": project_signals,
        }
