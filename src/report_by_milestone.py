"""One PDF per milestone, assembled from the saved sections and result files. Nothing is recomputed. Run after src.report_final, which writes 10_final_report.md."""
import re
import pandas as pd
from src import config as C, stats as S
from src.report_final import N, T_, gain, numbers, pv
from src.report_milestone import *

SEC = C.ROOT / "reports/sections"; DATE = "31 December 2026"
read = lambda n: tokens((SEC / f"{n}.md").read_text(encoding="utf-8").strip())
STEPS = ("01_audit", "02_missing_values", "03_outliers", "04_consistency", "05_preparation", "06_splits", "07_imputation", "08_features")


def part(text, head):
    """body of the section whose heading line starts with `head`, up to the next heading of the same or a higher level"""
    L = text.split("\n"); i = [k for k, l in enumerate(L) if l.startswith(head)]; assert len(i) == 1, (head, i); n = len(head) - len(head.lstrip("#"))
    j = next((k for k in range(i[0] + 1, len(L)) if re.match(rf"#{{1,{n}}} ", L[k])), len(L)); return "\n".join(L[i[0] + 1:j]).strip()


def references(text, final):
    """keeps the references cited in the text, numbered in order of appearance"""
    R = dict(re.findall(r"^- \[(\d+)\] (.+)$", part(final, "# References"), re.M)); order = list(dict.fromkeys(re.findall(r"\[(\d+)\]", text))); new = {k: str(i) for i, k in enumerate(order, 1)}
    return re.sub(r"\[(\d+)\]", lambda m: f"[{new[m[1]]}]", text) + "\n\n# References\n" + "\n".join(f"- [{new[k]}] {R[k]}" for k in order)


def milestone1():
    g = pd.read_csv(C.AUX / "cleaning_log.csv"); st = pd.read_csv(C.AUX / "stations.csv"); p = pd.read_csv(C.AUX / "partitions.csv").set_index("partition").samples; x = pd.read_parquet(C.ROOT / "data/processed/clean.parquet"); e = pd.read_csv(C.AUX / "extremes.csv").classification.value_counts(); T = {k: read(k) for k in STEPS}; acf = re.search(r"Mean ACF at lag 1 / 2 / 7 / 14 days \| ([\d.]+)", T["04_consistency"])[1]
    return f"""## Summary
- **Task:** at the end of day t, predict PM2.5 of day t+1 at the same station, using only data up to day t.
- **Data:** {g.rows_left.iloc[0]:,} raw rows become {g.rows_left.iloc[-1]:,} valid station-days from {(st.status == 'retained').sum()} stations. PM2.5 is never imputed.
- **Missing values:** {100 * (~x.has_satellite_row.astype(bool)).mean():.0f}% of station-days have no satellite row. They are kept, with missingness indicators.
- **Extremes:** {e.sum()} values above 100 µg/m³, of which {e['likely error']} are likely errors. They are kept and flagged.
- **Memory:** the mean autocorrelation of PM2.5 at one day is {acf}, so persistence is a serious baseline.
- **Prepared samples:** {p['development']:,} for development and {p['test']:,} for the final test. Splits are made by date and by site, and leakage is checked by automatic tests.
- This is a revised version. Our first version used predictors of the same day as the target (nowcasting); the pipeline was rebuilt for true forecasting.

""" + "\n\n".join(T.values()) + "\n\n# Next: milestone 2\nTraining, validation, test and evaluation of the Transformer against persistence, ElasticNet and XGBoost."


def milestone2(final):
    b = read("09_models"); t = pd.read_csv(TEST / "scores.csv").query("part == 'all'").groupby("model").rmse.mean(); cv = pd.read_csv(C.AUX / "cv_temporal_rmse.csv").set_index("model")["mean"]
    b = b.replace("| mase |", "| relative MAE |").replace("(MASE ", "(relative MAE ").replace("(step 3)", "(step 3 of the Milestone 1 report)").replace("# Step 9. ", "# 4. ").replace("# Step 10. ", "# 5. ").replace("# Next: milestone 3", "# 6. Next: milestone 3")
    for x, y in (("No statistical test has been run yet, so we do not claim that one is superior.", "The statistical tests are in the Milestone 3 report, so we do not claim here that one is superior."), ("These differences have not been tested statistically yet (milestone 3).", "These differences are tested statistically in the Milestone 3 report.")): assert b.count(x) == 1, x; b = b.replace(x, y)
    assert "mase" not in b.lower()
    f = lambda q: ", ".join(f"{N[m]} {q[m]:.2f}" for m in q.sort_values().index)
    return references(f"""## Summary
- **Models:** our Transformer, compared with persistence (tomorrow = today), ElasticNet and XGBoost on exactly the same samples.
- **Temporal cross-validation, mean RMSE (µg/m³):** {f(cv)}.
- **Final test, run once, RMSE (µg/m³):** {f(t)}. The Transformer is {gain(t[T_], t['persistence_pm25']):.0f}% better than persistence.
- **The three trained models are very close.** Statistical tests belong to milestone 3, so this report does not claim that one is superior.
- **All trained models have difficulty with polluted days.**
- Data and preparation are described in the Milestone 1 report.

# 1. Assigned technique: the Transformer
{part(final, '# 4. ')}

# 2. Architecture and pipeline
{part(final, '# 5. ')}

# 3. Experimental protocol
{part(final, '# 7. ')}

{b}""", final)


def milestone3(final):
    c = numbers()[1]; t = pd.read_csv(TEST / "scores.csv").query("part == 'all'").groupby("model")[["rmse", "mae", "r2"]].mean().reindex(N); dm = lambda i, k="rmse": c.loc[f"F.{k}.dm.{i}"]; pm = lambda i, k="rmse": c.loc[f"F.{k}.perm.{i}"]; both = lambda i: f"p = {pv(dm(i).p_value_corrected)} and {pv(pm(i).p_value_corrected)}".replace("= <", "<")
    assert all(q(1).significant and q(3).significant and not q(2).significant for q in (dm, pm)); G = pd.read_csv(C.RESULTS / "ablation.csv").query("cv_fold == -1 and cv_scheme == 'temporal'").set_index(["model_id", "variant"]).delta_vs_full; B = pd.read_csv(C.RESULTS / "ranking_stability.csv"); ok = int((B.rho_threshold_met & B.jaccard_threshold_met).sum())
    start = pd.DataFrame([[N[m], f"{r.rmse:.3f}", f"{r.mae:.3f}", f"{r.r2:.3f}"] for m, r in t.iterrows()], columns=["final test", "RMSE", "MAE", "R²"]); ex = part(final, "# 12. ")
    return references(f"""## Summary
- **Transformer against persistence:** significantly lower test RMSE ({both(1)}, Holm).
- **Transformer against XGBoost:** significant on this test period ({both(3)}), but the gain is below our practical threshold.
- **Transformer against ElasticNet:** not significant ({both(2)}).
- **Past PM2.5 is the only essential input:** without it, the RMSE of the Transformer rises by {G[(T_, 'remove_pm25_history')]:.2f} µg/m³.
- **Explanations:** PM2.5 history is always first. The ranking of the other variables is mostly unstable ({ok} of {len(B)} comparisons meet both thresholds).

# 1. Objective and starting point
Milestone 2 trained the four models and scored them once on the final test. This report asks whether the differences are real, robust and explainable.

{part(final, '# 2. ').split(chr(10) + chr(10), 1)[1]}

{table(start)}

No model was changed after the final test: the analyses below changed no setting.

# 2. Robustness
## Training size and sensitivity
{part(final, '## Training size and sensitivity')}

## Longer horizons (optional part)
{part(final, '## Longer horizons')}

# 3. Statistical analysis
{part(final, '# 9. ')}

# 4. Ablation analysis
{part(final, '# 10. ')}

# 5. Error analysis
{part(final, '# 11. ')}

# 6. Explainability
{ex}

# 7. Answers to the research questions
{part(final, '# 13. ')}

# 8. Limitations
{part(final, '# 14. ')}""", final)


def write(k, subtitle, text):
    out = C.ROOT / f"reports/generated/Report_Milestone_{k}_G19.pdf"; out.parent.mkdir(parents=True, exist_ok=True); foot = f"G19, Transformer. Milestone {k}: {subtitle}"
    B = [Paragraph("Next-day PM2.5 forecasting at Mediterranean stations with a Transformer", ParagraphStyle("t", fontName="DB", fontSize=17, leading=23, textColor=NAVY, spaceAfter=6)), Paragraph(f"Milestone {k} report: {subtitle}. Group G19", ParagraphStyle("s", parent=P0, fontSize=11, leading=15)), Paragraph(f"Zebiri Aya Nourhene. Supervisor: Ms. Bellatar. Master 1 Data Science, 2026-2027. {DATE}", P0), Spacer(1, 8)] + md(number(text))
    def deco(c, d): c.setFont("D", 7); c.setFillColor(colors.HexColor("#777777")); c.drawString(1.8 * cm, 1 * cm, foot); c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, str(d.page))
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm, title=f"PM2.5 forecasting, Milestone {k}, G19", author="Zebiri Aya Nourhene").build(B, onFirstPage=deco, onLaterPages=deco); print(out.name)


def main():
    final = read("10_final_report")
    write(1, "data exploration and preprocessing", milestone1()); write(2, "model training, validation, test and evaluation", milestone2(final)); write(3, "statistical testing and explainability", milestone3(final))


if __name__ == "__main__": main()
