"""
Streamlit analytics dashboard — 4 tabs querying DuckDB directly.

Run: streamlit run src/dashboard.py

Why DuckDB over BigQuery for this dashboard:
- Sumble's stack is DuckDB + PostgreSQL — this matches their setup exactly
- Zero infra: warehouse.duckdb is a single file, no cloud auth needed
- Sub-second queries on 10k records (columnar execution)
- Same SQL we'd write for BigQuery, just point at a different connection

Cache strategy: @st.cache_data(ttl=300) caches each query for 5 minutes,
so widget interactions don't re-run heavy aggregations on every render.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import pandas as pd
import plotly.express as px

from config import get_settings, setup_logging
from duckdb_store import DuckDBStore

logger = setup_logging("dashboard")
settings = get_settings()

st.set_page_config(
    page_title="Job Market Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ── Cached resources / queries ────────────────────────────────────────────────

@st.cache_resource
def _get_store() -> DuckDBStore:
    """Reuse a single DuckDB connection across reruns."""
    return DuckDBStore()


@st.cache_data(ttl=300)
def run_query(sql: str) -> pd.DataFrame:
    """All queries go through here — one place for caching + error handling."""
    try:
        return _get_store().query(sql)
    except Exception as e:
        st.error(f"Query failed: {e}")
        return pd.DataFrame()


# ── Tab 1: Market Overview ────────────────────────────────────────────────────

def render_market_overview() -> None:
    st.header("Market Overview")

    kpi = run_query("""
        SELECT
            COUNT(*) AS total_jobs,
            COUNT(*) FILTER (WHERE NOT is_duplicate) AS unique_jobs,
            COUNT(DISTINCT company_canonical) AS unique_companies,
            ROUND(AVG(quality_score), 1) AS avg_quality,
            MIN(scraped_at) AS earliest,
            MAX(scraped_at) AS latest
        FROM enriched_jobs
    """)

    if kpi.empty:
        st.warning("Warehouse is empty. Run `make scrape` then `python scripts/enrich_pipeline.py --no-kg` first.")
        return

    row = kpi.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total jobs", f"{int(row['total_jobs']):,}")
    c2.metric("Unique companies", f"{int(row['unique_companies']):,}")
    c3.metric("Unique jobs (dedup)", f"{int(row['unique_jobs']):,}")
    c4.metric("Avg quality", f"{row['avg_quality']}/100")

    st.caption(f"Date range: {str(row['earliest'])[:10]} → {str(row['latest'])[:10]}")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        df = run_query("""
            SELECT source_name, COUNT(*) AS cnt
            FROM enriched_jobs WHERE NOT is_duplicate
            GROUP BY source_name ORDER BY cnt DESC
        """)
        if not df.empty:
            fig = px.bar(
                df, x='cnt', y='source_name', orientation='h',
                title="Jobs by Source",
                color='cnt', color_continuous_scale='Blues',
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        df = run_query("""
            SELECT remote_type, COUNT(*) AS cnt
            FROM enriched_jobs
            WHERE NOT is_duplicate AND remote_type != 'unknown'
            GROUP BY remote_type
        """)
        if not df.empty:
            fig = px.pie(
                df, names='remote_type', values='cnt',
                title="Remote vs Hybrid vs Onsite",
                color_discrete_map={'remote': '#2196F3', 'hybrid': '#FF9800', 'onsite': '#4CAF50'},
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        df = run_query("""
            SELECT seniority, COUNT(*) AS cnt
            FROM enriched_jobs WHERE NOT is_duplicate
            GROUP BY seniority ORDER BY cnt DESC
        """)
        if not df.empty:
            fig = px.bar(
                df, x='seniority', y='cnt',
                title="Jobs by Seniority",
                color='cnt', color_continuous_scale='Viridis',
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        df = run_query("""
            SELECT DATE_TRUNC('day', CAST(scraped_at AS TIMESTAMP)) AS date, COUNT(*) AS cnt
            FROM enriched_jobs
            WHERE scraped_at IS NOT NULL
            GROUP BY date ORDER BY date
        """)
        if not df.empty:
            fig = px.line(df, x='date', y='cnt', title="Jobs Scraped Over Time")
            fig.update_traces(line_color='#2196F3')
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)


# ── Tab 2: Tech Stack Intelligence ───────────────────────────────────────────

def render_tech_intelligence() -> None:
    st.header("Tech Stack Intelligence")

    df = run_query("""
        SELECT t.tech AS tech, COUNT(*) AS frequency
        FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
        WHERE NOT e.is_duplicate
        GROUP BY t.tech
        ORDER BY frequency DESC
        LIMIT 30
    """)

    if not df.empty:
        fig = px.bar(
            df, x='frequency', y='tech', orientation='h',
            title="Top 30 Most In-Demand Technologies",
            color='frequency', color_continuous_scale='Reds',
        )
        fig.update_layout(height=700, showlegend=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        df = run_query("""
            WITH cats AS (
                SELECT
                    CAST(t.tech AS VARCHAR) AS tech,
                    json_extract_string(e.tech_categories, '$.' || t.tech) AS category
                FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
                WHERE NOT e.is_duplicate
            )
            SELECT category, COUNT(*) AS cnt
            FROM cats
            WHERE category IS NOT NULL
            GROUP BY category ORDER BY cnt DESC
        """)
        if not df.empty:
            fig = px.bar(
                df, x='category', y='cnt',
                title="Tech by Category",
                color='category',
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        df = run_query("""
            SELECT e.seniority, t.tech, COUNT(*) AS cnt
            FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
            WHERE NOT e.is_duplicate
              AND e.seniority IN ('junior', 'mid', 'senior', 'lead', 'principal')
              AND t.tech IN (
                  SELECT t2.tech
                  FROM enriched_jobs e2, UNNEST(e2.tech_stack_normalized) AS t2(tech)
                  WHERE NOT e2.is_duplicate
                  GROUP BY t2.tech ORDER BY COUNT(*) DESC LIMIT 10
              )
            GROUP BY e.seniority, t.tech
        """)
        if not df.empty:
            pivot = df.pivot_table(index='tech', columns='seniority', values='cnt', fill_value=0)
            fig = px.imshow(
                pivot,
                title="Tech × Seniority (top 10 techs)",
                color_continuous_scale='Blues',
                aspect='auto',
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Co-occurrence: top 12 techs")
    top12 = run_query("""
        SELECT t.tech AS tech
        FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
        WHERE NOT e.is_duplicate
        GROUP BY t.tech ORDER BY COUNT(*) DESC LIMIT 12
    """)
    if not top12.empty:
        techs = top12['tech'].tolist()
        cooc = run_query(f"""
            SELECT a.tech AS tech_a, b.tech AS tech_b, COUNT(*) AS cnt
            FROM enriched_jobs e,
                 UNNEST(e.tech_stack_normalized) AS a(tech),
                 UNNEST(e.tech_stack_normalized) AS b(tech)
            WHERE NOT e.is_duplicate
              AND a.tech != b.tech
              AND a.tech IN ({','.join(repr(t) for t in techs)})
              AND b.tech IN ({','.join(repr(t) for t in techs)})
            GROUP BY a.tech, b.tech
        """)
        if not cooc.empty:
            mat = cooc.pivot(index='tech_a', columns='tech_b', values='cnt').fillna(0)
            fig = px.imshow(mat, title="Tech co-occurrence count", color_continuous_scale='Blues')
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)


# ── Tab 3: Company Intelligence ──────────────────────────────────────────────

def render_company_intelligence() -> None:
    st.header("Company Intelligence")

    col1, col2 = st.columns(2)

    with col1:
        df = run_query("""
            SELECT company_canonical, COUNT(*) AS jobs
            FROM enriched_jobs
            WHERE NOT is_duplicate AND company_canonical != ''
            GROUP BY company_canonical
            ORDER BY jobs DESC LIMIT 30
        """)
        if not df.empty:
            fig = px.bar(
                df, x='jobs', y='company_canonical', orientation='h',
                title="Top 30 Hiring Companies",
                color='jobs', color_continuous_scale='Teal',
            )
            fig.update_layout(height=700, showlegend=False, yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        df = run_query("""
            SELECT company_confidence, COUNT(*) AS cnt
            FROM enriched_jobs GROUP BY company_confidence
        """)
        if not df.empty:
            fig = px.pie(
                df, names='company_confidence', values='cnt',
                title="Company Normalization Confidence",
                color_discrete_map={'high': '#4CAF50', 'medium': '#FF9800', 'low': '#F44336'},
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        df = run_query("""
            SELECT labeler_source, COUNT(*) AS cnt
            FROM enriched_jobs GROUP BY labeler_source
        """)
        if not df.empty:
            fig = px.pie(
                df, names='labeler_source', values='cnt',
                title="Labeler Source",
                color_discrete_map={'llm': '#9C27B0', 'rule_based': '#2196F3', 'huggingface': '#4CAF50'},
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Companies with low normalization confidence (review queue)")
    df = run_query("""
        SELECT company_raw, COUNT(*) AS freq
        FROM enriched_jobs
        WHERE company_confidence = 'low' AND company_raw != ''
        GROUP BY company_raw ORDER BY freq DESC LIMIT 25
    """)
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ── Tab 4: Data Quality Report ────────────────────────────────────────────────

def render_quality_report() -> None:
    st.header("Data Quality Report")

    col1, col2 = st.columns(2)

    with col1:
        df = run_query("""
            SELECT CAST(FLOOR(quality_score / 10) * 10 AS INT) AS bucket, COUNT(*) AS cnt
            FROM enriched_jobs GROUP BY bucket ORDER BY bucket
        """)
        if not df.empty:
            fig = px.bar(
                df, x='bucket', y='cnt',
                title="Quality Score Distribution (10-point buckets)",
                color='cnt', color_continuous_scale='RdYlGn',
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        df = run_query("""
            SELECT quality_tier, COUNT(*) AS cnt FROM enriched_jobs GROUP BY quality_tier
        """)
        if not df.empty:
            fig = px.pie(
                df, names='quality_tier', values='cnt',
                title="Quality Tier Breakdown",
                color_discrete_map={
                    'high_quality': '#4CAF50',
                    'medium_quality': '#FF9800',
                    'low_quality': '#F44336',
                },
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        df = run_query("""
            SELECT
                quality_tier,
                COUNT(*) FILTER (WHERE is_duplicate) AS duplicates,
                COUNT(*) FILTER (WHERE NOT is_duplicate) AS unique_records
            FROM enriched_jobs GROUP BY quality_tier
        """)
        if not df.empty:
            df_long = df.melt(id_vars='quality_tier', var_name='kind', value_name='cnt')
            fig = px.bar(
                df_long, x='quality_tier', y='cnt', color='kind',
                title="Duplicates vs Unique by Quality Tier",
                color_discrete_map={'duplicates': '#F44336', 'unique_records': '#2196F3'},
                barmode='stack',
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        df = run_query("""
            SELECT
                AVG(description_length) AS avg_desc_len,
                MIN(description_length) AS min_desc_len,
                MAX(description_length) AS max_desc_len,
                AVG(LIST_LENGTH(tech_stack_normalized)) AS avg_techs_per_job
            FROM enriched_jobs WHERE NOT is_duplicate
        """)
        if not df.empty:
            r = df.iloc[0]
            st.metric("Avg description length", f"{int(r['avg_desc_len']):,} chars")
            st.metric("Avg techs / job", f"{r['avg_techs_per_job']:.1f}")
            st.metric("Description length range", f"{int(r['min_desc_len']):,} – {int(r['max_desc_len']):,}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("Job Market Intelligence Dashboard")
    db_path = settings.processed_data_path / "warehouse.duckdb"
    st.caption(f"DuckDB warehouse: `{db_path}`  ·  Powered by DuckDB + Streamlit")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Market Overview",
        "💻 Tech Stack Intelligence",
        "🏢 Company Intelligence",
        "✅ Data Quality Report",
    ])

    with tab1:
        render_market_overview()
    with tab2:
        render_tech_intelligence()
    with tab3:
        render_company_intelligence()
    with tab4:
        render_quality_report()


if __name__ == "__main__":
    main()
