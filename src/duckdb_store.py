"""
DuckDB analytical store — replaces BigQuery as the warehouse layer.

Why DuckDB over BigQuery for this project:
- In-process: no server, no cloud credentials required to query locally
- Reads Parquet/JSONL files directly without importing them first
- Can ATTACH to PostgreSQL as a foreign data wrapper — unified query layer
  over both the operational DB (Postgres) and analytical files (Parquet)
- Sub-second analytical queries on 50k records on a laptop
- Columnar execution: GROUP BY + aggregations are 10-100x faster than row stores

Interview talking point:
  "We use DuckDB the same way Sumble does — as an in-process OLAP layer that
   sits on top of our Parquet exports and Postgres tables. The key insight is
   you don't need a separate analytics server at this scale."
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from config import get_settings, setup_logging

logger = setup_logging("duckdb_store")
settings = get_settings()

DB_PATH = settings.processed_data_path / "warehouse.duckdb"


# ── Schema DDL ────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS enriched_jobs (
    job_id              VARCHAR PRIMARY KEY,
    scraped_at          TIMESTAMPTZ,
    title               VARCHAR,
    company_raw         VARCHAR,
    company_canonical   VARCHAR,
    company_confidence  VARCHAR,
    company_domain      VARCHAR,       -- URL→company mapping (new vs BigQuery)
    location            VARCHAR,
    remote_type         VARCHAR,
    seniority           VARCHAR,
    seniority_confidence VARCHAR,
    tech_stack          VARCHAR[],
    tech_stack_normalized VARCHAR[],
    tech_categories     JSON,
    key_responsibilities VARCHAR[],
    quality_score       DOUBLE,
    quality_tier        VARCHAR,
    is_duplicate        BOOLEAN,
    source_url          VARCHAR,
    source_name         VARCHAR,       -- "linkedin" | "indeed" | "career_page" | "serp"
    description_length  INTEGER,
    labeler_source      VARCHAR,
    parent_company      VARCHAR,       -- from knowledge graph
    subsidiary_of       VARCHAR,
    serp_validated      BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS tech_signals (
    id              INTEGER PRIMARY KEY,
    company_canonical VARCHAR,
    tech            VARCHAR,
    category        VARCHAR,
    frequency       INTEGER DEFAULT 1,
    first_seen      DATE,
    last_seen       DATE
);

CREATE TABLE IF NOT EXISTS company_signals (
    company_canonical   VARCHAR PRIMARY KEY,
    company_domain      VARCHAR,
    hq_location         VARCHAR,
    employee_count_signal VARCHAR,  -- "startup" | "mid" | "large"
    parent_company      VARCHAR,
    subsidiaries        VARCHAR[],
    tech_stack_top10    VARCHAR[],
    serp_validated      BOOLEAN DEFAULT FALSE,
    updated_at          TIMESTAMPTZ DEFAULT NOW()
);
"""


class DuckDBStore:
    """
    Analytical warehouse using DuckDB.

    Uses a persistent .duckdb file so data survives process restarts.
    Can optionally ATTACH to Postgres for cross-database joins.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._path = db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(db_path))
        self._init_schema()
        logger.info("DuckDB store initialised", extra={"path": str(db_path)})

    def _init_schema(self) -> None:
        self._conn.execute(_DDL)

    def attach_postgres(self) -> None:
        """
        Attach the Supabase Postgres database as a foreign data wrapper.
        After this, you can JOIN duckdb tables with postgres tables in one query:
          SELECT * FROM enriched_jobs j
          JOIN postgres.company_ontology c ON j.company_canonical = c.canonical_name
        """
        try:
            self._conn.execute("INSTALL postgres; LOAD postgres;")
            self._conn.execute(
                f"ATTACH '{settings.supabase_url}' AS postgres (TYPE POSTGRES, READ_ONLY);"
            )
            logger.info("Postgres attached to DuckDB")
        except Exception as e:
            logger.warning("Postgres attach failed", extra={"error": str(e)})

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert_batch(self, records: list[dict]) -> dict:
        """
        INSERT OR REPLACE for a batch of enriched records.
        Idempotent — safe to call multiple times with the same data.
        """
        if not records:
            return {"upserted": 0, "errors": 0}

        rows = [self._prepare_row(r) for r in records]
        df = pd.DataFrame(rows)

        try:
            # DELETE existing rows by job_id then INSERT — workaround for
            # DuckDB's "List Update is not supported" on INSERT OR REPLACE
            job_ids = [r["job_id"] for r in rows]
            placeholders = ", ".join(["?" for _ in job_ids])
            self._conn.execute(f"DELETE FROM enriched_jobs WHERE job_id IN ({placeholders})", job_ids)
            self._conn.execute("INSERT INTO enriched_jobs SELECT * FROM df")
            loaded = len(rows)
            logger.info("DuckDB upsert complete", extra={"rows": loaded})
            return {"upserted": loaded, "errors": 0}
        except Exception as e:
            logger.error("DuckDB upsert failed", extra={"error": str(e)}, exc_info=True)
            return {"upserted": 0, "errors": len(rows)}

    def upsert_tech_signals(self, company: str, techs: list[dict]) -> None:
        """Track tech frequency per company — feeds the knowledge graph."""
        today = datetime.utcnow().date().isoformat()
        for tech in techs:
            self._conn.execute("""
                INSERT INTO tech_signals (id, company_canonical, tech, category, frequency, first_seen, last_seen)
                VALUES (nextval('seq_tech_signals'), ?, ?, ?, 1, ?, ?)
                ON CONFLICT (company_canonical, tech) DO UPDATE SET
                    frequency = tech_signals.frequency + 1,
                    last_seen = excluded.last_seen
            """, [company, tech.get("name"), tech.get("category"), today, today])

    def upsert_company_signal(self, signal: dict) -> None:
        """Upsert a company-level signal row."""
        self._conn.execute("""
            INSERT OR REPLACE INTO company_signals
            (company_canonical, company_domain, hq_location, employee_count_signal,
             parent_company, subsidiaries, tech_stack_top10, serp_validated, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NOW())
        """, [
            signal.get("company_canonical"),
            signal.get("company_domain"),
            signal.get("hq_location"),
            signal.get("employee_count_signal"),
            signal.get("parent_company"),
            signal.get("subsidiaries", []),
            signal.get("tech_stack_top10", []),
            signal.get("serp_validated", False),
        ])

    # ── Read / Analytics ──────────────────────────────────────────────────────

    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Generic query — returns a pandas DataFrame."""
        try:
            if params:
                return self._conn.execute(sql, params).df()
            return self._conn.execute(sql).df()
        except Exception as e:
            logger.error("DuckDB query failed", extra={"error": str(e), "sql": sql[:100]})
            return pd.DataFrame()

    def top_techs(self, limit: int = 30) -> pd.DataFrame:
        return self.query("""
            SELECT t.tech AS tech, COUNT(*) AS frequency
            FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
            WHERE e.is_duplicate = FALSE
            GROUP BY t.tech
            ORDER BY frequency DESC
            LIMIT ?
        """, [limit])

    def quality_distribution(self) -> pd.DataFrame:
        return self.query("""
            SELECT
                quality_tier,
                COUNT(*) AS count,
                ROUND(AVG(quality_score), 2) AS avg_score,
                COUNT(*) FILTER (WHERE is_duplicate) AS duplicates
            FROM enriched_jobs
            GROUP BY quality_tier
            ORDER BY avg_score DESC
        """)

    def tech_by_seniority(self) -> pd.DataFrame:
        """Which techs appear at which seniority levels — key signal for Sumble."""
        return self.query("""
            SELECT
                e.seniority,
                t.tech,
                COUNT(*) AS cnt
            FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
            WHERE e.is_duplicate = FALSE
              AND e.seniority IN ('junior', 'mid', 'senior', 'lead', 'principal')
            GROUP BY e.seniority, t.tech
            HAVING cnt > 2
            ORDER BY e.seniority, cnt DESC
        """)

    def company_tech_matrix(self, top_n_companies: int = 20) -> pd.DataFrame:
        """
        Company × tech matrix — this is directly what Sumble sells.
        Shows which companies use which tech stacks.
        """
        return self.query("""
            WITH top_companies AS (
                SELECT company_canonical
                FROM enriched_jobs
                WHERE is_duplicate = FALSE
                GROUP BY company_canonical
                ORDER BY COUNT(*) DESC
                LIMIT ?
            )
            SELECT
                j.company_canonical,
                t.tech,
                COUNT(*) AS signal_count
            FROM enriched_jobs j
            JOIN top_companies tc ON j.company_canonical = tc.company_canonical
            CROSS JOIN UNNEST(j.tech_stack_normalized) AS t(tech)
            WHERE j.is_duplicate = FALSE
            GROUP BY j.company_canonical, t.tech
            ORDER BY j.company_canonical, signal_count DESC
        """, [top_n_companies])

    def export_parquet(self, output_dir: Path | None = None) -> Path:
        """
        Export enriched_jobs to Parquet.
        DuckDB can then query this file directly without re-importing:
          duckdb.query("SELECT * FROM 'enriched_jobs.parquet' WHERE quality_tier = 'high_quality'")
        """
        out = output_dir or settings.processed_data_path
        path = out / "enriched_jobs.parquet"
        self._conn.execute(f"COPY enriched_jobs TO '{path}' (FORMAT PARQUET)")
        logger.info("Exported to Parquet", extra={"path": str(path)})
        return path

    def stats(self) -> dict:
        row = self.query("""
            SELECT
                COUNT(*) AS total,
                COUNT(DISTINCT company_canonical) AS unique_companies,
                COUNT(*) FILTER (WHERE is_duplicate = FALSE) AS unique_jobs,
                COUNT(*) FILTER (WHERE quality_tier = 'high_quality') AS high_quality,
                ROUND(AVG(quality_score), 2) AS avg_quality
            FROM enriched_jobs
        """).iloc[0].to_dict() if not self.query("SELECT COUNT(*) FROM enriched_jobs").empty else {}
        return row

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _prepare_row(self, r: dict) -> dict:
        return {
            "job_id": str(r.get("job_id", "")),
            "scraped_at": r.get("scraped_at", datetime.utcnow().isoformat()),
            "title": r.get("title", "")[:500],
            "company_raw": r.get("company_raw", "")[:300],
            "company_canonical": r.get("company_canonical", "")[:300],
            "company_confidence": r.get("company_confidence", "low"),
            "company_domain": r.get("company_domain", ""),
            "location": r.get("location", "")[:200],
            "remote_type": r.get("remote_type", "unknown"),
            "seniority": r.get("seniority", "mid"),
            "seniority_confidence": r.get("seniority_confidence", "low"),
            "tech_stack": r.get("tech_stack", [])[:50],
            "tech_stack_normalized": r.get("tech_stack_normalized", [])[:50],
            "tech_categories": json.dumps(r.get("tech_categories", {})),
            "key_responsibilities": r.get("key_responsibilities", [])[:10],
            "quality_score": float(r.get("quality_score", 0)),
            "quality_tier": r.get("quality_tier", "low_quality"),
            "is_duplicate": bool(r.get("is_duplicate", False)),
            "source_url": r.get("source_url", "")[:1000],
            "source_name": r.get("source_name", "linkedin"),
            "description_length": int(r.get("description_length", 0)),
            "labeler_source": r.get("labeler_source", "rule_based"),
            "parent_company": r.get("parent_company", ""),
            "subsidiary_of": r.get("subsidiary_of", ""),
            "serp_validated": bool(r.get("serp_validated", False)),
        }

    def close(self) -> None:
        self._conn.close()
