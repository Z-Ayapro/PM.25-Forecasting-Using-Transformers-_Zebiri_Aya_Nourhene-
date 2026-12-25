"""Milestones 1 and 2 report (PDF). Text of steps 1-8 comes from reports/sections; the results come from the saved cross-validation and final test files. Missing runs are written NOT RUN."""
import json, re, sys
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import matplotlib, os
from src import config as C, consolidate as K, metrics as M
from src.sections_phase1 import table
from src.plot_style import *

SRC = C.AUX / "cv"; TEST = C.AUX / "test"; OUT = C.ROOT / "reports/Report_Milestones_1_2_G19.pdf"; NAMES = dict(persistence_pm25="Persistence", elasticnet_pm25="ElasticNet", xgb_pm25="XGBoost", transformer_pm25="Transformer"); COL = dict(zip(NAMES, ("#777777", AQUA, ORANGE, BLUE)))
_f = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/")
for n, f in (("D", "DejaVuSans"), ("DB", "DejaVuSans-Bold"), ("DI", "DejaVuSans-Oblique"), ("DM", "DejaVuSansMono")): pdfmetrics.registerFont(TTFont(n, _f + f + ".ttf"))
pdfmetrics.registerFontFamily("D", normal="D", bold="DB", italic="DI", boldItalic="DB"); NAVY = colors.HexColor("#1f4e79"); W = A4[0] - 3.6 * cm
P0 = ParagraphStyle("p", fontName="D", fontSize=8.8, leading=12.6, spaceAfter=5); BUL = ParagraphStyle("b", parent=P0, leftIndent=11, bulletIndent=2, spaceAfter=3); H1 = ParagraphStyle("h1", fontName="DB", fontSize=13.5, leading=18, textColor=NAVY, spaceBefore=10, spaceAfter=5, keepWithNext=1); H2 = ParagraphStyle("h2", fontName="DB", fontSize=10, leading=14, textColor=NAVY, spaceBefore=6, spaceAfter=3, keepWithNext=1); CAP = ParagraphStyle("c", fontName="DI", fontSize=7.6, leading=10, spaceAfter=8)


def inline(t): t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"); t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t); t = re.sub(r"(?<!\*)\*([^* ][^*]*?)\*(?!\*)", r"<i>\1</i>", t); return re.sub(r"`(.+?)`", r'<font name="DM" size="7.6">\1</font>', t)


def md(text):
    S = []; L = text.split("\n"); i = 0
    while i < len(L):
        l = L[i].strip()
        if l.startswith("|"):
            R = []
            while i < len(L) and L[i].strip().startswith("|"): R.append([c.strip() for c in L[i].strip().strip("|").split("|")]); i += 1
            R = [R[0]] + R[2:]; n = len(R[0]); fs = 7.4 if n <= 6 else 6.4 if n <= 9 else 5.6; st = ParagraphStyle("t", fontName="D", fontSize=fs, leading=fs * 1.28); hd = ParagraphStyle("h", parent=st, fontName="DB"); lens = [min(max(max(len(w) for r in R for w in re.split(r"[ _/]", r[c]) or [""]) * 1.25 + 1, max(len(r[c]) for r in R) ** .75, 4), 40) for c in range(n)]; k = [W * v / sum(lens) for v in lens]
            t = Table([[Paragraph(inline(c) if "`" in c else inline(c).replace("_", "_\u200b"), hd if j == 0 else st) for c in r] for j, r in enumerate(R)], k, repeatRows=1); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3edf7")), ("LINEBELOW", (0, 0), (-1, -1), .3, colors.HexColor("#cccccc")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)])); S += [t, Spacer(1, 7)]; continue
        g = re.match(r"!\[(.*)\]\((.*)\)", l)
        if g: im = Image(str(C.FIGS / os.path.basename(g[2]))); r = im.imageHeight / im.imageWidth; w = min(W, 11 * cm / r); im.drawWidth, im.drawHeight = w, w * r; S.append(KeepTogether([im, Paragraph(inline(g[1]), CAP)]))
        elif l.startswith("# "): S += [CondPageBreak(6 * cm), Paragraph(inline(l[2:]), H1)]
        elif l.startswith("## "): S.append(Paragraph(inline(l[3:]), H2))
        elif l.startswith("- "): S.append(Paragraph(inline(l[2:]), BUL, bulletText="•"))
        elif l: S.append(Paragraph(inline(l), P0))
        i += 1
    return S


def results(note):
    R, F, S = K.official(SRC, note); order = list(NAMES); T = F[F.scheme == "temporal"].pivot(index="model", columns="fold", values="rmse").reindex(index=order, columns=range(1, 6)); miss = [f"{NAMES[m]}, fold {k}" for m in order for k in T if pd.isna(T.loc[m, k])]
    T["mean"] = T.mean(axis=1).where(T.notna().all(axis=1)); show = T.map(lambda v: "NOT RUN" if pd.isna(v) else f"{v:.2f}"); show.insert(0, "model", [NAMES[m] for m in order]); show.columns = ["RMSE", *[f"fold {k}" for k in range(1, 6)], "mean"]
    common = [k for k in range(1, 6) if T[k].notna().all()]; A = F[(F.scheme == "temporal") & F.fold.isin(common)].groupby("model")[K.MAIN].mean().reindex(order) if common else None
    f, ax = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1.2, 1]})
    for i, m in enumerate(order): ax[0].bar(np.arange(1, 6) + (i - 1.5) * .2, T.loc[m, list(range(1, 6))].astype(float), .18, color=COL[m], label=NAMES[m])
    ax[0].set(title="RMSE by temporal fold (µg/m³)", xlabel="fold", xticks=range(1, 6)); ax[0].legend(fontsize=8); B = pd.DataFrame({m: {k: np.nan for k in M.LEVELS} for m in order}); Q = {}
    for m in order:
        P = [pd.read_parquet(p) for k in common if (p := SRC / "predictions" / f"{m}__temporal__{k}__full.parquet").exists()]
        if P: q = pd.concat(P).groupby("sample_id")[["y", "y_pred", "pm25_origin"]].mean(); Q[m] = q; s = M.scores(q.y, q.y_pred, q.pm25_origin); B[m] = pd.Series({k: s[f"rmse_{k}"] for k in M.LEVELS})
    for i, m in enumerate(order): ax[1].bar(np.arange(4) + (i - 1.5) * .2, B[m], .18, color=COL[m])
    ax[1].set(title="RMSE by PM2.5 level (log scale)", yscale="log", xticks=range(4), xticklabels=["<10", "10-25", "25-50", ">50"], xlabel="observed PM2.5 (µg/m³)"); save(f, "20_cv_results"); T.round(4).to_csv(C.AUX / "cv_temporal_rmse.csv"); B.round(3).to_csv(C.AUX / "cv_rmse_by_level.csv")
    O = []
    for m in order:
        r = [NAMES[m]]
        for s in ("temporal", "spatial", "standard"): q = S[(S.model == m) & (S.scheme == s) & (S.metric == "rmse")]; r.append(f"{q['mean'].iloc[0]:.2f} ± {q['std'].iloc[0]:.2f}" if len(q) and q.folds.iloc[0] == 5 else "NOT RUN")
        O.append(r)
    O = pd.DataFrame(O, columns=["RMSE, mean ± std of 5 folds", "temporal", "spatial", "random (diagnostic)"])
    if miss: raise SystemExit("temporal runs missing: " + ", ".join(miss))
    z = A.rmse; t, p = z["transformer_pm25"], z["persistence_pm25"]; best = z.idxmin(); tr = [m for m in order if m != "persistence_pm25"]; wins = {m: [k for k in range(1, 6) if T[k].idxmin() == m] for m in order}; ot = z[tr[:2]]; near = ot.idxmin(); no3 = T[[1, 2, 4, 5]].mean(axis=1); L = []
    L.append(f"- **Temporal validation:** lowest mean RMSE for **{NAMES[best]}** ({z[best]:.2f} µg/m³). Transformer {t:.2f}, {NAMES[near]} {ot.min():.2f}, persistence {p:.2f}. The Transformer is {abs(100 * (t - p) / p):.1f} % {'better' if t < p else 'worse'} than persistence.")
    L.append(f"- **The three trained models are very close.** The best model by fold is: " + "; ".join(f"{NAMES[m]} in fold{'s' if len(k) > 1 else ''} {', '.join(map(str, k))}" for m, k in wins.items() if k) + f". Without fold 3, the mean RMSE is {no3['transformer_pm25']:.2f} for the Transformer, {no3['elasticnet_pm25']:.2f} for ElasticNet and {no3['xgb_pm25']:.2f} for XGBoost. No statistical test has been run yet, so we do not claim that one is superior.")
    L.append(f"- **MAE hardly improves on persistence in time:** {A.mae['transformer_pm25']:.2f} against {A.mae['persistence_pm25']:.2f} (MASE {A.mase['transformer_pm25']:.2f}, where 1 means equal to persistence).")
    sp = S[(S.scheme == "spatial") & S.metric.isin(["rmse", "mase"])].pivot(index="model", columns="metric", values="mean"); full = S[(S.metric == "rmse") & (S.folds == 5)].groupby("scheme").model.nunique(); rd = S[(S.scheme == "standard") & (S.metric == "rmse")].set_index("model")["mean"]
    if full.get("spatial", 0) == 4: b = sp.rmse.idxmin(); L.append(f"- **New stations (spatial folds):** lowest RMSE for {NAMES[b]} ({sp.rmse[b]:.2f}). Transformer {sp.rmse['transformer_pm25']:.2f}, XGBoost {sp.rmse['xgb_pm25']:.2f}, ElasticNet {sp.rmse['elasticnet_pm25']:.2f}, persistence {sp.rmse['persistence_pm25']:.2f}. The new station still gives its own past PM2.5, so this measures transfer to a new *instrumented* station.")
    if full.get("standard", 0) == 4: L.append("- Random folds are a diagnostic only, because neighbouring days and stations are in both training and validation. RMSE(random) minus RMSE(temporal): " + ", ".join(f"{NAMES[m]} {rd[m] - z[m]:+.2f}" for m in order) + ". The folds contain different days, so this difference mixes leakage and difficulty.")
    L.append(f"- Days above 50 µg/m³ are badly predicted by every model (RMSE {B.loc['gt50'].min():.0f} to {B.loc['gt50'].max():.0f}). These few days, partly likely sensor errors, dominate RMSE.")
    m2 = A.rename(index=NAMES).round(3).reset_index().rename(columns={"model": "mean of 5 temporal folds"}); E = pd.DataFrame([dict(json.loads(q.read_text())) for q in sorted((SRC / "runs").glob("*__temporal__*__full.json"))]); cost = []
    for m in tr: q = E[E.model == m]; i = pd.DataFrame([v for x in q.seeds for v in x.values()]); cost.append({"model": NAMES[m], "trials per fold": int(q.n_trials.max()), "search per fold (min)": f"{q.search_time_sec.mean() / 60:.1f}", "one fit (s)": f"{i.fit_time_sec.mean():.1f}"})
    w = pd.read_csv(C.AUX / "window_choice.csv").groupby("window").inner_rmse.mean()
    ex = pd.read_csv(C.AUX / "extremes.csv", parse_dates=["date"]); v = pd.read_csv(C.AUX / "fold_table.csv", parse_dates=["validation_from", "validation_to"]).query("scheme == 'temporal' and fold == 3").iloc[0]; in3 = int(ex.date.between(v.validation_from, v.validation_to).sum()); test, LT = final_section()
    return f"""# Step 9. Model training and optimisation

## Methods
Four models on exactly the same samples: persistence (PM2.5 of tomorrow = today), ElasticNet, XGBoost and our **Transformer** (small encoder, absent days masked, calendar of the target day added before the output). Validation is nested: hyperparameters and the number of epochs are chosen on an inner validation set inside each training fold, then the model is refitted and the outer fold is scored once.

Search budget: 25 grid points for ElasticNet, 15 trials for XGBoost and for the Transformer, and at most 60 epochs with early stopping. The planned 50 trials were reduced to 15 because we only have a CPU. XGBoost and the Transformer are averaged over 3 seeds (42, 43, 44).

The input window was compared once, with a fixed Transformer, on inner validation data only. Mean inner RMSE: {', '.join(f'{k} days {x:.3f}' for k, x in w.items())}. The three are almost equal; we keep {w.idxmin()} days.

## Results
{table(show)}

{table(m2)}

{table(O)}

![RMSE by temporal fold, and RMSE by pollution level](../figures/20_cv_results.png)

Cost of the search and training on our CPU (5 jobs in parallel; time when the PC was asleep may be included in the search time):

{table(pd.DataFrame(cost))}

## Interpretation
{chr(10).join(L)}
- MAPE is very high for all models because many PM2.5 values are close to zero. It should not be used to rank them.
- Fold 3 (March 2021 to June 2022) is much harder for all models, because it contains {in3} of the {len(ex)} values above 100 µg/m³ (step 3).

## Decisions
| Decision | Reason |
|---|---|
| Same folds, samples, metrics and seeds for every model | a fair comparison |
| Report RMSE by pollution level | the average hides the errors on polluted days |

{test}
# Next: milestone 3
- Robustness, training size and ablation.
- Statistical tests.
- Explainability and error analysis.
""", L, LT


def final_section():
    head = "# Step 10. Final evaluation\n\n"; tail = "\nTransparency: the exploratory analysis describes the test period (levels, new stations), and an abandoned early attempt computed the errors of two simple rules on it (persistence and a 7-day mean). These facts were not used to choose any model setting.\n"
    if not (TEST / "scores.csv").exists(): return head + f"**NOT RUN.** The test period (target dates from {C.TEST_START}) is used only once, after all model settings are frozen.\n" + tail, [f"- **Final test on the period from {C.TEST_START}: NOT RUN.**"]
    Q = pd.read_csv(TEST / "scores.csv"); K_ = json.loads((C.RESULTS / "test_lock.json").read_text()); Z = json.loads((C.ROOT / "configs/frozen.json").read_text())["models"]; A = Q.groupby(["part", "model"])[[*K.MAIN, "n", *[f"rmse_{k}" for k in M.LEVELS]]].mean(); a = A.loc["all"].reindex(NAMES); order = list(NAMES); one = lambda d: d.rename(index=NAMES).reset_index()
    t1 = one(a[K.MAIN].round(3)).rename(columns={"model": "test, mean over seeds"}); sd = Q[Q.part == "all"].groupby("model").rmse.std(); t2 = pd.DataFrame([[n] + [f"{A.loc[(k, m), 'rmse']:.2f}" for m in order] + [f"{int(A.loc[(k, order[0]), 'n']):,}"] for k, n in (("all", "whole test"), ("year_2025", "year 2025"), ("without_gibraltar", "without Gibraltar"))], columns=["RMSE", *NAMES.values(), "samples"]); t3 = pd.DataFrame([[n] + [f"{a.loc[m, f'rmse_{k}']:.2f}" for m in order] for k, n in (("lt10", "below 10"), ("10_25", "10 to 25"), ("25_50", "25 to 50"), ("gt50", "above 50"))], columns=["RMSE by observed PM2.5", *NAMES.values()])
    mo = sorted(k for k in Q.part.unique() if k.startswith("month_")); f, ax = plt.subplots(figsize=(10, 3.1))
    for m in order: ax.plot([k[6:] for k in mo], [A.loc[(k, m), "rmse"] for k in mo], color=COL[m], lw=2, marker="o", ms=4, label=NAMES[m])
    ax.set(title="Final test: RMSE by month (µg/m³)"); ax.tick_params(axis="x", rotation=60); ax.legend(fontsize=8); save(f, "21_final_test_by_month"); r = a.rmse; b = r.idxmin(); t, p = r["transformer_pm25"], r["persistence_pm25"]; rank = list(r.sort_values().index)
    L = [f"- **Final test (once, {int(a.n.iloc[0]):,} samples from {C.TEST_START}):** RMSE " + ", ".join(f"{NAMES[m]} {r[m]:.2f}" for m in rank) + f". The best model is **{NAMES[b]}**; the Transformer is number {rank.index('transformer_pm25') + 1} of 4 and {abs(100 * (t - p) / p):.1f} % {'better' if t < p else 'worse'} than persistence. MAE: Transformer {a.mae['transformer_pm25']:.2f}, persistence {a.mae['persistence_pm25']:.2f}."]
    hp = "\n".join(f"- {NAMES[m]}: " + ", ".join(f"{k} = {v}" for k, v in Z[m]["hyperparameters"].items()) + (f", {Z[m]['epoch']} epochs" if m == "transformer_pm25" else "") for m in order[1:])
    return head + f"""## Methods
One last search on the whole development set (inner temporal split) gave one configuration per model. These settings were frozen and committed. Each model was then trained on all development data and scored **once** on the test period, on {K_['timestamp'][:10]}. A lock file refuses a second run.

{hp}

## Results
{table(t1)}

{table(t2)}

{table(t3)}

![RMSE of the four models for each month of the test period](../figures/21_final_test_by_month.png)

## Interpretation
{L[0]}
- **Polluted days are the weak point.** Lowest RMSE by observed level: {'; '.join(f"{n}: {NAMES[a[f'rmse_{k}'].idxmin()]}" for k, n in (("lt10", "below 10"), ("10_25", "10 to 25"), ("25_50", "25 to 50"), ("gt50", "above 50")))}. For the Transformer, the RMSE is {a.loc['transformer_pm25', 'rmse_gt50']:.1f} above 50 µg/m³, against {a.loc['persistence_pm25', 'rmse_gt50']:.1f} for persistence. The models should not be used alone to warn about pollution peaks.
- The RMSE changes with the seed by a standard deviation of {sd['transformer_pm25']:.3f} for the Transformer and {sd['xgb_pm25']:.3f} for XGBoost.
- The test period includes stations that do not exist in the development data, such as Gibraltar, where values are unusual. This is why the results are also given without it.
- These differences have not been tested statistically yet (milestone 3).
""" + tail, L


def main():
    note = "nested CV, 15 trials (ElasticNet 25), at most 60 epochs"; body, L, LT = results(note); g = pd.read_csv(C.AUX / "cleaning_log.csv"); st = pd.read_csv(C.AUX / "stations.csv")
    (C.ROOT / "reports/sections/09_models.md").write_text(body, encoding="utf-8")
    S = [Paragraph("Next-day PM2.5 forecasting at Mediterranean stations with a Transformer", ParagraphStyle("t", fontName="DB", fontSize=17, leading=23, textColor=NAVY, spaceAfter=6)), Paragraph("Report on Milestones 1 and 2. Group G19", ParagraphStyle("s", parent=P0, fontSize=11, leading=15)), Paragraph("Zebiri Aya Nourhene. Supervisor: Ms. Bellatar. Master 1 Data Science, 2026-2027. 25 December 2026", P0), Spacer(1, 8)]
    S += md(f"""## Summary
- Task: at the end of day t, predict PM2.5 of day t+1 at the same station, using only data up to day t.
- Data: {g.rows_left.iloc[-1]:,} valid station-days from {(st.status == 'retained').sum()} stations after cleaning. PM2.5 is never imputed.
- Validation: 5 temporal folds (main), 5 spatial folds, 5 random folds (diagnostic only). Leakage is checked by automatic tests.
{chr(10).join(L)}
{chr(10).join(LT)}
""")
    for i in ("01_audit", "02_missing_values", "03_outliers", "04_consistency", "05_preparation", "06_splits", "07_imputation", "08_features"): S += md((C.ROOT / f"reports/sections/{i}.md").read_text(encoding="utf-8"))
    S += md(body)
    def deco(c, d): c.setFont("D", 7); c.setFillColor(colors.HexColor("#777777")); c.drawString(1.8 * cm, 1 * cm, "G19, Transformer. Milestones 1 and 2"); c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, str(d.page))
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm, title="PM2.5 forecasting, Milestones 1 and 2, G19", author="Zebiri Aya Nourhene").build(S, onFirstPage=deco, onLaterPages=deco); print("report ok"); print(body[1000:4500])


if __name__ == "__main__": main()
