---
name: world-data-taxonomy-modeling
description: Multi-domain quantitative financial and macroeconomic modeling across institutional data taxonomies: integrating real economic activity (FRED), GICS sector rotations, Fama-French style factors, corporate bond credit spreads, commodity term volatility surfaces, and cross-sectional valuation multiples.
version: 1.0.0
author: hypo-harness
tags: [macro, gics-sectors, factors, credit-spreads, fundamentals, valuation, cross-asset, fred, volatility-surface]
---

# World Financial Data Taxonomy & Multi-Domain Modeling Skill

## Overview
This skill operationalizes an institutional-grade, multi-domain quantitative modeling framework built on the data-harness lake. It bridges **Macroeconomic Activity**, **11 GICS Sectors**, **Smart Beta Factors**, **Credit Spreads & Maritime Transport**, **Implied Volatility Surfaces**, and **Corporate Accounting Fundamentals**.

Data comes from **data-harness** (skill `data-harness`; `references/domains/macro.md`, `references/domains/indices-etf-factors.md`, `references/domains/instruments.md`), never copied here. Find series with `dh macro "unemployment"`, `dh instruments XLF`, columns and caveats with `dh describe <table>`:
* `macro_series` (+ `macro_series_meta`, `macro_release_calendar`): FRED PCE inflation, unemployment, NFCI, breakeven inflation, 10Y-2Y spread, M2, Debt/GDP, high-yield OAS. Slow series carry `available_at`: join on it.
* `etf_ohlcv_1d`: the 11 GICS sector SPDRs (XLK, XLF, XLV, XLE, XLY, XLP, XLI, XLB, XLU, XLRE, XLC), factor ETFs (MTUM, QUAL, USMV, VLUE, VUG, IJR, IJH, NOBL), credit and duration ETFs (LQD, HYG, EMB, TIP, SHY, TLT, MUB, BDRY)
* `index_ohlcv_1d`: implied-volatility indices (VIX, VVIX, OVX, GVZ); `factor_returns_1d`: Fama-French factors
* `fundamental_facts`, `fundamental_ratios`, `fundamental_snapshot` (statement facts point-in-time on `available_at`; the snapshot is a current valuation view, not history), `classification` (sectors)
* Python: `import data_harness as dh; dh.load("etf_ohlcv_1d", symbols=["XLF"], start="2010-01-01")` returns a Polars DataFrame

---

## 1. Macroeconomic Regime Quadrants & GICS Sector Rotation

Constructs a 4-regime macro framework based on growth ($\Delta \text{Unemployment}_t$) and inflation ($\Delta \text{PCE}_t$):
$$\text{Regime}_t = \begin{cases}
\text{Reflation (Growth} \uparrow, \text{Inflation} \uparrow\text{)}: & \text{Overweight Energy (XLE), Materials (XLB), Financials (XLF)} \\
\text{Expansion (Growth} \uparrow, \text{Inflation} \downarrow\text{)}: & \text{Overweight Tech (XLK), Consumer Discretionary (XLY)} \\
\text{Stagflation (Growth} \downarrow, \text{Inflation} \uparrow\text{)}: & \text{Overweight Commodities, Energy (XLE), Cash / TIPS (TIP)} \\
\text{Contraction (Growth} \downarrow, \text{Inflation} \downarrow\text{)}: & \text{Overweight Utilities (XLU), Consumer Staples (XLP), Treasuries (TLT)}
\end{cases}$$

```python
import polars as pl
import numpy as np

def classify_macro_regimes(df: pl.DataFrame) -> pl.DataFrame:
    """df: monthly frame with date, pce_headline_inflation_index, unemployment_rate_pct, term_spread_10y_2y, built from dh.load("macro_series", ...) series (pivot series_id -> column)."""
    df = df.sort("date")
    
    return (
        df.with_columns([
            pl.col("pce_headline_inflation_index").pct_change(12).alias("inflation_yoy"),
            pl.col("unemployment_rate_pct").diff(12).alias("d_unrate_12m"),
            pl.col("term_spread_10y_2y").alias("yield_curve_slope")
        ])
        .with_columns([
            pl.when((pl.col("d_unrate_12m") < 0) & (pl.col("inflation_yoy") > 0.025))
            .then(pl.lit("REFLATION"))
            .when((pl.col("d_unrate_12m") < 0) & (pl.col("inflation_yoy") <= 0.025))
            .then(pl.lit("GOLDILOCKS_EXPANSION"))
            .when((pl.col("d_unrate_12m") >= 0) & (pl.col("inflation_yoy") > 0.025))
            .then(pl.lit("STAGFLATION"))
            .otherwise(pl.lit("DEFLATIONARY_CONTRACTION"))
            .alias("macro_quadrant")
        ])
    )
```

---

## 2. Credit Spread & Financial Conditions Transmission

High Yield Option-Adjusted Spread ($\text{HY OAS}$) and Chicago Fed Financial Conditions Index ($\text{NFCI}$) serve as forward indicators of market liquidity and default risk.

```python
import polars as pl
import statsmodels.api as sm

def test_credit_conditions_transmission(df_macro: pl.DataFrame, df_etf: pl.DataFrame):
    """df_macro: date (the `available_at` date of the release), high_yield_option_adjusted_spread_bps, chicago_fed_financial_conditions_index from dh.load("macro_series", ...);
    df_etf = dh.load("etf_ohlcv_1d", symbols=["XLF"])."""
    df_macro = df_macro.select(["date", "high_yield_option_adjusted_spread_bps", "chicago_fed_financial_conditions_index"]).drop_nulls().sort("date")
    df_sec = df_etf.filter(pl.col("symbol") == "XLF").sort("date").select(["date", pl.col("close").pct_change().alias("financials_ret")]).drop_nulls()
    
    aligned = df_sec.join_asof(df_macro, on="date", strategy="backward").drop_nulls()
    
    y = aligned["financials_ret"].to_numpy()
    X = sm.add_constant(aligned.select(["high_yield_option_adjusted_spread_bps", "chicago_fed_financial_conditions_index"]).to_numpy())
    
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {
        "beta_hy_spread": float(model.params[1]),
        "pvalue_hy_spread": float(model.pvalues[1]),
        "beta_nfci": float(model.params[2]),
        "pvalue_nfci": float(model.pvalues[2]),
        "r2": float(model.rsquared)
    }
```

---

## 3. Cross-Asset Volatility Spillovers & Supply Chain Stress

Models the interaction between equity risk ($\text{VIX}$), commodity shocks ($\text{OVX}, \text{GVZ}$), and global shipping freight rates ($\text{BDRY}$):

```python
import polars as pl
import numpy as np

def analyze_cross_asset_stress(df_vol: pl.DataFrame, df_etf: pl.DataFrame):
    """df_vol: date, vix_equity, vvix_vol_of_vol, ovx_crude_oil, gvz_gold (close of the VIX, VVIX, OVX, GVZ symbols of dh "index_ohlcv_1d", pivoted wide); df_etf = dh.load("etf_ohlcv_1d", symbols=["BDRY"])."""
    df_bdry = (df_etf.filter(pl.col("symbol") == "BDRY").sort("date")
               .select(["date", pl.col("close").pct_change().alias("freight_returns"), pl.col("close").alias("freight_price")]))
    
    merged = df_vol.join(df_bdry, on="date", how="inner").drop_nulls()
    
    # Correlation matrix of cross-asset stress
    stress_cols = ["vix_equity", "vvix_vol_of_vol", "ovx_crude_oil", "gvz_gold", "freight_returns"]
    corr_df = merged.select(stress_cols).to_pandas().corr()
    
    return {
        "observations": len(merged),
        "correlation_matrix": corr_df.to_dict()
    }
```

---

## 4. Fundamental Quality & Valuation Alpha Screen

Combines institutional valuation multiples with profitability hurdles:
$$\text{Composite Quality Score}_i = \mathcal{Z}(\text{ROE}_i) + \mathcal{Z}(\text{Operating Margin}_i) - \mathcal{Z}(\text{Debt-to-Equity}_i) - \mathcal{Z}(\text{P/E}_i)$$

```python
import polars as pl

def rank_global_fundamentals(df: pl.DataFrame) -> pl.DataFrame:
    """df: one row per symbol with pe_trailing, roe, operating_margin, debt_to_equity, taken as of a date from dh.fundamentals_asof(...) (point-in-time, never the latest snapshot for a backtest)."""
    df = df.filter(pl.col("pe_trailing").is_not_null() & (pl.col("pe_trailing") > 0))
    
    return (
        df.with_columns([
            ((pl.col("roe") - pl.col("roe").mean()) / pl.col("roe").std()).alias("z_roe"),
            ((pl.col("operating_margin") - pl.col("operating_margin").mean()) / pl.col("operating_margin").std()).alias("z_op_margin"),
            ((pl.col("pe_trailing") - pl.col("pe_trailing").mean()) / pl.col("pe_trailing").std()).alias("z_pe"),
            ((pl.col("debt_to_equity").fill_null(0.0) - pl.col("debt_to_equity").fill_null(0.0).mean()) / pl.col("debt_to_equity").fill_null(0.0).std()).alias("z_debt"),
        ])
        .with_columns(
            (pl.col("z_roe") + pl.col("z_op_margin") - 0.5 * pl.col("z_pe") - 0.5 * pl.col("z_debt")).alias("composite_quality_score")
        )
        .sort("composite_quality_score", descending=True)
    )
```

---

## 5. Non-Negotiables
1. **Low-Frequency Alignment**: When merging monthly FRED indicators with daily market series, always use zero-copy backward as-of joins (`join_asof(..., strategy="backward")`). Never look forward.
2. **Missing Multiples Handling**: Avoid arbitrary zero-imputation on P/E or debt multiples. For firms with negative earnings, assign negative trailing P/E to lowest quintile or filter by positive EBITDA.
3. **Transaction Costs**: Sector rotation strategies must deduct minimum 10 bps two-way friction on liquid SPDR ETFs.
