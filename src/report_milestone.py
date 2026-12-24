"""Milestones 1 and 2 report (PDF). Text of steps 1-8 comes from reports/sections; the results come from the preliminary runs. Missing runs are written NOT RUN."""
import re, sys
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

SRC = C.AUX / "preliminary"; OUT = C.ROOT / "reports/Report_Milestones_1_2_G19.pdf"; NAMES = dict(persistence_pm25="Persistence", elasticnet_pm25="ElasticNet", xgb_pm25="XGBoost", transformer_pm25="Transformer"); COL = dict(zip(NAMES, ("#777777", AQUA, ORANGE, BLUE)))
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
    ax[1].set(title="RMSE by PM2.5 level (log scale)", yscale="log", xticks=range(4), xticklabels=["<10", "10-25", "25-50", ">50"], xlabel="observed PM2.5 (µg/m³)"); save(f, "20_preliminary_results"); T.round(4).to_csv(C.AUX / "preliminary_temporal_rmse.csv"); B.round(3).to_csv(C.AUX / "preliminary_rmse_by_level.csv")
    O = []
    for m in order:
        r = [NAMES[m]]
        for s in ("temporal", "spatial", "standard"): q = S[(S.model == m) & (S.scheme == s) & (S.metric == "rmse")]; r.append(f"{q['mean'].iloc[0]:.2f} ± {q['std'].iloc[0]:.2f}" if len(q) and q.folds.iloc[0] == 5 else "NOT RUN")
        O.append(r)
    O = pd.DataFrame(O, columns=["RMSE, mean ± std of 5 folds", "temporal", "spatial", "random (diagnostic)"]); L = []
    if common:
        z = A.rmse; best = z.idxmin(); t, p = z["transformer_pm25"], z["persistence_pm25"]; others = [m for m in order[1:3] if z[m] < t]
        L = [f"- Lowest mean RMSE on the common folds: **{NAMES[best]}** ({z[best]:.2f} µg/m³).", f"- The Transformer is {abs(100 * (t - p) / p):.1f} % {'better' if t < p else 'worse'} than persistence in RMSE." + (f" It is **behind {' and '.join(NAMES[m] for m in others)}** in this preliminary run." if others else " It also has a lower RMSE than ElasticNet and XGBoost in this preliminary run.") + " No statistical test has been run, so small differences prove nothing.", f"- **On MAE, the gain is almost zero:** {A.mae['transformer_pm25']:.2f} for the Transformer and {A.mae['persistence_pm25']:.2f} for persistence (MASE {A.mase['transformer_pm25']:.2f}, where 1 means equal to persistence). The models mainly avoid very large errors; on ordinary days they are not clearly better than repeating the value of today.", f"- Days above 50 µg/m³ are badly predicted by every model (RMSE {B.loc['gt50'].min():.0f} to {B.loc['gt50'].max():.0f}). These few days, partly likely sensor errors, dominate RMSE, above all in fold 3."]
    m2 = A.rename(index=NAMES).round(3).reset_index().rename(columns={"model": "mean of common folds"}) if common else pd.DataFrame()
    ex = pd.read_csv(C.AUX / "extremes.csv", parse_dates=["date"]); v = pd.read_csv(C.AUX / "fold_table.csv", parse_dates=["validation_from", "validation_to"]).query("scheme == 'temporal' and fold == 3").iloc[0]; in3 = int(ex.date.between(v.validation_from, v.validation_to).sum())
    return f"""# Step 9. Model training and optimisation (preliminary)

## Methods
Four models on exactly the same samples: persistence (PM2.5 of tomorrow = today), ElasticNet, XGBoost and our **Transformer** (small encoder, 14-day window, absent days masked, calendar of the target day added before the output). Validation is nested: hyperparameters and the number of epochs are chosen on an inner validation set inside each training fold, then the model is refitted and the outer fold is scored once.

**These results are preliminary.** The search is short: 5 trials for XGBoost and the Transformer and at most 15 epochs, instead of the planned 15 trials and 60 epochs. The Transformer and XGBoost are averaged over 3 seeds. The full run is planned next and will replace these numbers.

## Results
{table(show)}
{'Not finished: ' + ', '.join(miss) + '.' if miss else 'All temporal runs are complete.'}

{'Mean over the folds available for all models (folds ' + ', '.join(map(str, common)) + '):' if common else ''}

{table(m2) if common else ''}
{table(O)}
![Preliminary results: RMSE by fold, and RMSE by pollution level on the common folds](../figures/20_preliminary_results.png)

## Interpretation
{chr(10).join(L)}
- MAPE is very high for all models because many PM2.5 values are close to zero. It should not be used to rank them.
- Fold 3 (March 2021 to June 2022) is much harder for all models, because it contains {in3} of the {len(ex)} values above 100 µg/m³ (step 3).

## Decisions
| Decision | Reason |
|---|---|
| Keep the same folds, samples and metrics in the full run | the ranking must not be influenced by these first results |
| Report RMSE by pollution level | the average hides the errors on polluted days |

# Step 10. Final evaluation

**NOT RUN.** The test period (target dates from {C.TEST_START}) can be used only once, after all model settings are frozen. Using it now with a short search would waste it.

Transparency: the exploratory analysis describes the test period (levels, new stations), and an abandoned early attempt computed the errors of two simple rules on it (persistence and a 7-day mean). No trained model has been scored on it.

# Remaining work
- Full cross-validation, including the Transformer on spatial and random folds.
- Robustness, training size and ablation.
- Statistical tests and explainability.
- Final test, once.
""", L


def main():
    note = "PRELIMINARY: 5 trials, at most 15 epochs"; body, L = results(note); g = pd.read_csv(C.AUX / "cleaning_log.csv"); st = pd.read_csv(C.AUX / "stations.csv")
    (C.ROOT / "reports/sections/09_preliminary_models.md").write_text(body, encoding="utf-8")
    S = [Paragraph("Next-day PM2.5 forecasting at Mediterranean stations with a Transformer", ParagraphStyle("t", fontName="DB", fontSize=17, leading=23, textColor=NAVY, spaceAfter=6)), Paragraph("Report on Milestones 1 and 2 (preliminary model results). Group G19", ParagraphStyle("s", parent=P0, fontSize=11, leading=15)), Paragraph("Zebiri Aya Nourhene. Supervisor: Ms. Bellatar. Master 1 Data Science, 2026-2027. 24 December 2026", P0), Spacer(1, 8)]
    S += md(f"""## Summary
- Task: at the end of day t, predict PM2.5 of day t+1 at the same station, using only data up to day t.
- Data: {g.rows_left.iloc[-1]:,} valid station-days from {(st.status == 'retained').sum()} stations after cleaning. PM2.5 is never imputed.
- Validation: 5 temporal folds (main), 5 spatial folds, 5 random folds (diagnostic only). Leakage is checked by automatic tests.
{chr(10).join(L)}
- **Final test on the period from {C.TEST_START}: NOT RUN.** Model results in this report are preliminary.
""")
    for i in ("01_audit", "02_missing_values", "03_outliers", "04_consistency", "05_preparation", "06_splits", "07_imputation", "08_features"): S += md((C.ROOT / f"reports/sections/{i}.md").read_text(encoding="utf-8"))
    S += md(body)
    def deco(c, d): c.setFont("D", 7); c.setFillColor(colors.HexColor("#777777")); c.drawString(1.8 * cm, 1 * cm, "G19, Transformer. Milestones 1 and 2, preliminary model results"); c.drawRightString(A4[0] - 1.8 * cm, 1 * cm, str(d.page))
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm, title="PM2.5 forecasting, Milestones 1 and 2, G19", author="Zebiri Aya Nourhene").build(S, onFirstPage=deco, onLaterPages=deco); print("report ok"); print(body[1000:4500])


if __name__ == "__main__": main()
