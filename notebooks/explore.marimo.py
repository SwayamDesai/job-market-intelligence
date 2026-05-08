"""
Advanced Marimo reactive notebook for job market intelligence.

Run with: marimo run notebooks/explore.marimo.py
Edit interactively: marimo edit notebooks/explore.marimo.py
"""
import marimo as mo

app = mo.App(width="full")


@app.cell
def __():
    import marimo as mo
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

    import duckdb
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from config import get_settings

    settings = get_settings()
    DB_PATH = str(settings.processed_data_path / "warehouse.duckdb")
    conn = duckdb.connect(DB_PATH, read_only=True)
    return DB_PATH, conn, duckdb, go, mo, pd, px, settings


@app.cell
def __(conn, mo):
    stats = conn.execute("""
        SELECT
            COUNT(*)                                            AS total_jobs,
            COUNT(DISTINCT company_canonical)                   AS unique_companies,
            COUNT(*) FILTER (WHERE is_duplicate = FALSE)        AS unique_jobs,
            COUNT(*) FILTER (WHERE quality_tier = 'high_quality') AS high_quality,
            ROUND(AVG(quality_score), 1)                        AS avg_quality,
            COUNT(*) FILTER (WHERE remote_type = 'remote')      AS remote_jobs,
            COUNT(*) FILTER (WHERE remote_type = 'hybrid')      AS hybrid_jobs
        FROM enriched_jobs
    """).fetchone()

    mo.md(f"""
    # 🧠 Job Market Intelligence
    **{stats[0]:,} jobs · {stats[1]} companies · {stats[2]:,} unique · avg quality {stats[4]}/100**
    """)
    return (stats,)


@app.cell
def __(mo, stats):
    mo.hstack([
        mo.stat(label="Total Jobs",       value=f"{stats[0]:,}"),
        mo.stat(label="Companies",        value=f"{stats[1]:,}"),
        mo.stat(label="Unique Jobs",      value=f"{stats[2]:,}"),
        mo.stat(label="High Quality",     value=f"{stats[3]:,}"),
        mo.stat(label="Avg Quality",      value=f"{stats[4]}/100"),
        mo.stat(label="Remote Jobs",      value=f"{stats[5]:,}"),
        mo.stat(label="Hybrid Jobs",      value=f"{stats[6]:,}"),
    ], justify="start")
    return


@app.cell
def __(mo):
    mo.md("---")
    return


# ── Global Controls ───────────────────────────────────────────────────────────

@app.cell
def __(mo):
    quality_threshold = mo.ui.slider(
        start=0, stop=100, step=5, value=60,
        label="Min quality score"
    )
    top_n = mo.ui.slider(
        start=5, stop=50, step=5, value=20,
        label="Top N results"
    )
    seniority_filter = mo.ui.dropdown(
        options=["all", "junior", "mid", "senior", "lead", "principal"],
        value="all",
        label="Seniority"
    )
    remote_filter = mo.ui.dropdown(
        options=["all", "remote", "hybrid", "onsite"],
        value="all",
        label="Remote type"
    )
    mo.hstack([quality_threshold, top_n, seniority_filter, remote_filter])
    return quality_threshold, top_n, seniority_filter, remote_filter


# ── Tabs ──────────────────────────────────────────────────────────────────────

@app.cell
def __(conn, mo, px, quality_threshold, top_n, seniority_filter, remote_filter):
    def _where(extra=""):
        clauses = [
            "is_duplicate = FALSE",
            f"quality_score >= {quality_threshold.value}",
        ]
        if seniority_filter.value != "all":
            clauses.append(f"seniority = '{seniority_filter.value}'")
        if remote_filter.value != "all":
            clauses.append(f"remote_type = '{remote_filter.value}'")
        if extra:
            clauses.append(extra)
        return "WHERE " + " AND ".join(clauses)

    # ── Tab 1: Top Companies ─────────────────────────────────────────────────
    co_df = conn.execute(f"""
        SELECT company_canonical, COUNT(*) AS job_count,
               ROUND(AVG(quality_score), 1) AS avg_quality,
               MODE(seniority) AS top_seniority
        FROM enriched_jobs
        {_where("company_canonical != ''")}
        GROUP BY company_canonical
        ORDER BY job_count DESC
        LIMIT {top_n.value}
    """).df()

    fig_companies = px.bar(
        co_df, x="job_count", y="company_canonical", orientation="h",
        color="avg_quality", color_continuous_scale="Blues",
        hover_data=["avg_quality", "top_seniority"],
        title=f"Top {top_n.value} Companies by Hiring Volume",
        height=max(400, top_n.value * 22),
        labels={"job_count": "Job Count", "company_canonical": "Company"},
    )
    fig_companies.update_layout(yaxis={"categoryorder": "total ascending"})

    # ── Tab 2: Tech Stack ────────────────────────────────────────────────────
    tech_df = conn.execute(f"""
        SELECT t.tech, COUNT(*) AS frequency
        FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
        {_where()}
        GROUP BY t.tech
        ORDER BY frequency DESC
        LIMIT {top_n.value}
    """).df()

    fig_tech = px.bar(
        tech_df, x="tech", y="frequency",
        color="frequency", color_continuous_scale="Reds",
        title=f"Top {top_n.value} Technologies",
        labels={"tech": "Technology", "frequency": "Job Count"},
    )
    fig_tech.update_xaxes(tickangle=45)

    # ── Tab 3: Tech Treemap ──────────────────────────────────────────────────
    cat_df = conn.execute(f"""
        SELECT t.tech, COUNT(*) AS cnt
        FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
        {_where()}
        GROUP BY t.tech
        ORDER BY cnt DESC
        LIMIT 40
    """).df()

    fig_tree = px.treemap(
        cat_df, path=["tech"], values="cnt",
        color="cnt", color_continuous_scale="RdBu",
        title="Tech Stack Treemap (top 40)",
    )

    # ── Tab 4: Seniority × Tech Heatmap ─────────────────────────────────────
    heat_df = conn.execute(f"""
        SELECT e.seniority, t.tech, COUNT(*) AS cnt
        FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
        WHERE e.is_duplicate = FALSE
          AND e.quality_score >= {quality_threshold.value}
          AND e.seniority IN ('junior','mid','senior','lead','principal')
        GROUP BY e.seniority, t.tech
        HAVING cnt > 3
        ORDER BY cnt DESC
        LIMIT 300
    """).df()

    fig_heat = None
    if not heat_df.empty:
        pivot = heat_df.pivot_table(
            index="tech", columns="seniority", values="cnt", fill_value=0
        ).head(25)
        fig_heat = px.imshow(
            pivot,
            title="Seniority × Tech Heatmap (top 25 techs)",
            color_continuous_scale="Blues",
            aspect="auto",
            height=600,
        )

    # ── Tab 5: Company × Tech Matrix ────────────────────────────────────────
    matrix_df = conn.execute(f"""
        WITH top_cos AS (
            SELECT company_canonical FROM enriched_jobs
            {_where("company_canonical != ''")}
            GROUP BY company_canonical ORDER BY COUNT(*) DESC LIMIT 15
        ),
        top_techs_list AS (
            SELECT t.tech FROM enriched_jobs e,
            UNNEST(e.tech_stack_normalized) AS t(tech)
            {_where()}
            GROUP BY t.tech ORDER BY COUNT(*) DESC LIMIT 15
        )
        SELECT j.company_canonical, t.tech, COUNT(*) AS cnt
        FROM enriched_jobs j, UNNEST(j.tech_stack_normalized) AS t(tech)
        WHERE j.company_canonical IN (SELECT company_canonical FROM top_cos)
          AND j.is_duplicate = FALSE
          AND t.tech IN (SELECT tech FROM top_techs_list)
        GROUP BY j.company_canonical, t.tech
    """).df()

    fig_matrix = None
    if not matrix_df.empty:
        pivot_m = matrix_df.pivot_table(
            index="company_canonical", columns="tech", values="cnt", fill_value=0
        )
        fig_matrix = px.imshow(
            pivot_m,
            title="Company × Tech Matrix (Sumble's core product)",
            color_continuous_scale="Greens",
            aspect="auto",
            height=500,
            text_auto=True,
        )

    # ── Tab 6: Remote Distribution ───────────────────────────────────────────
    remote_df = conn.execute(f"""
        SELECT remote_type, COUNT(*) AS cnt
        FROM enriched_jobs
        {_where("remote_type != 'unknown'")}
        GROUP BY remote_type ORDER BY cnt DESC
    """).df()

    fig_remote = px.pie(
        remote_df, names="remote_type", values="cnt",
        title="Remote Work Distribution",
    )

    # ── Tab 7: Seniority Distribution ────────────────────────────────────────
    sen_df = conn.execute(f"""
        SELECT seniority, COUNT(*) AS cnt,
               ROUND(AVG(quality_score), 1) AS avg_quality
        FROM enriched_jobs
        {_where("seniority != 'unknown'")}
        GROUP BY seniority ORDER BY cnt DESC
    """).df()

    fig_seniority = px.bar(
        sen_df, x="seniority", y="cnt",
        color="avg_quality", color_continuous_scale="Viridis",
        title="Seniority Distribution",
        labels={"cnt": "Job Count", "seniority": "Seniority Level"},
    )

    # ── Tab 8: Hiring Velocity ────────────────────────────────────────────────
    velocity_df = conn.execute(f"""
        SELECT
            STRFTIME(CAST(scraped_at AS TIMESTAMP), '%Y-%m-%d') AS date,
            COUNT(*) AS jobs_posted
        FROM enriched_jobs
        {_where()}
        GROUP BY date
        ORDER BY date
    """).df()

    fig_velocity = px.line(
        velocity_df, x="date", y="jobs_posted",
        title="Jobs Scraped Over Time",
        labels={"jobs_posted": "Jobs", "date": "Date"},
    ) if not velocity_df.empty else None

    mo.ui.tabs({
        "🏢 Top Companies":   mo.ui.plotly(fig_companies),
        "⚙️ Tech Stack":      mo.ui.plotly(fig_tech),
        "🌳 Tech Treemap":    mo.ui.plotly(fig_tree),
        "🔥 Seniority×Tech":  mo.ui.plotly(fig_heat) if fig_heat else mo.md("_No data_"),
        "🗺️ Company×Tech":   mo.ui.plotly(fig_matrix) if fig_matrix else mo.md("_No data_"),
        "🌐 Remote Work":     mo.ui.plotly(fig_remote),
        "📊 Seniority":       mo.ui.plotly(fig_seniority),
        "📈 Hiring Velocity": mo.ui.plotly(fig_velocity) if fig_velocity else mo.md("_No data_"),
    })
    return


# ── Company Deep Dive ─────────────────────────────────────────────────────────

@app.cell
def __(conn, mo):
    mo.md("---\n## 🔍 Company Deep Dive")
    return


@app.cell
def __(conn, mo):
    companies = conn.execute("""
        SELECT DISTINCT company_canonical FROM enriched_jobs
        WHERE company_canonical != ''
        ORDER BY company_canonical
    """).df()["company_canonical"].tolist()

    company_picker = mo.ui.dropdown(
        options=companies,
        value=companies[0] if companies else None,
        label="Select company",
    )
    company_picker
    return companies, company_picker


@app.cell
def __(company_picker, conn, mo, px):
    if company_picker.value:
        profile = conn.execute(f"""
            SELECT
                COUNT(*) AS total_jobs,
                COUNT(*) FILTER (WHERE is_duplicate = FALSE) AS unique_jobs,
                ROUND(AVG(quality_score), 1) AS avg_quality,
                MODE(seniority) AS top_seniority,
                MODE(remote_type) AS top_remote,
                company_domain
            FROM enriched_jobs
            WHERE company_canonical = '{company_picker.value}'
            GROUP BY company_domain
        """).fetchone()

        tech_profile = conn.execute(f"""
            SELECT t.tech, COUNT(*) AS cnt
            FROM enriched_jobs e, UNNEST(e.tech_stack_normalized) AS t(tech)
            WHERE e.company_canonical = '{company_picker.value}'
              AND e.is_duplicate = FALSE
            GROUP BY t.tech ORDER BY cnt DESC LIMIT 15
        """).df()

        if profile:
            stats_row = mo.hstack([
                mo.stat(label="Total Jobs",    value=str(profile[0])),
                mo.stat(label="Unique Jobs",   value=str(profile[1])),
                mo.stat(label="Avg Quality",   value=f"{profile[2]}/100"),
                mo.stat(label="Top Seniority", value=str(profile[3])),
                mo.stat(label="Remote Type",   value=str(profile[4])),
                mo.stat(label="Domain",        value=str(profile[5] or "—")),
            ])

            fig_profile = px.bar(
                tech_profile, x="cnt", y="tech", orientation="h",
                title=f"{company_picker.value} — Tech Stack",
                color="cnt", color_continuous_scale="Blues",
                height=400,
            )
            fig_profile.update_layout(yaxis={"categoryorder": "total ascending"})

            mo.vstack([stats_row, mo.ui.plotly(fig_profile)])
        else:
            mo.md("_No data for this company._")
    else:
        mo.md("_Select a company above._")
    return


# ── SQL Explorer ──────────────────────────────────────────────────────────────

@app.cell
def __(mo):
    mo.md("---\n## 🖥️ Raw SQL Explorer\nRun any DuckDB query against the warehouse.")
    return


@app.cell
def __(mo):
    _default_sql = (
        "SELECT company_canonical, COUNT(*) AS jobs,\n"
        "       ROUND(AVG(quality_score), 1) AS avg_quality,\n"
        "       MODE(seniority) AS top_seniority\n"
        "FROM enriched_jobs\n"
        "WHERE is_duplicate = FALSE\n"
        "GROUP BY company_canonical\n"
        "ORDER BY jobs DESC\n"
        "LIMIT 20"
    )
    sql_input = mo.ui.text_area(
        value=_default_sql,
        label="DuckDB SQL",
        rows=8,
        full_width=True,
    )
    sql_input
    return (sql_input,)


@app.cell
def __(conn, mo, sql_input):
    try:
        result_df = conn.execute(sql_input.value).df()
        mo.vstack([
            mo.md(f"_{len(result_df):,} rows returned_"),
            mo.ui.table(result_df),
        ])
    except Exception as e:
        mo.callout(mo.md(f"**Query error:** `{e}`"), kind="danger")
    return


if __name__ == "__main__":
    app.run()
