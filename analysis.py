from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score
import seaborn as sns
import matplotlib.pyplot as plt
from logistic_regression_functions import loo_auc, run_model

from config import CONFIG

print(f"Run name: {CONFIG["run_name"]}")
np.random.seed(42)
Path("./analysis/plots").mkdir(parents = True, exist_ok = True)
suffix = "_" + CONFIG["run_name"] if CONFIG["run_name"] else ""

# Original authors' visual styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': 'Times New Roman',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
BLUE = '#2563EB'
ORANGE = '#F97316'
GRAY = "#B5B7BB"
TRAIN_COLOR = '#2563EB'
TEST_COLOR = '#F97316'


# ---Create Dataframes for all analysis---
# DF_PIPE: df_trials for Swedish and English
#   Word-level trial results for all parameter combinations and random seeds, for train/test/gap.
DF_S = pd.read_pickle(f"./results/swedish/df_trials{suffix}.pkl")
DF_S["language"] = "swedish"
DF_E = pd.read_pickle(f"./results/english/df_trials{suffix}.pkl")
DF_E["language"] = "english"
DF_PIPE = pd.concat([DF_S, DF_E])
del DF_S
del DF_E

# DF_AUC: df_auc for Swedish and English
#   Trial-level AUC results for test vs gap CSLS metrics
DF_S = pd.read_pickle(f"./results/swedish/df_aucs{suffix}.pkl")
DF_S["language"] = "swedish"
DF_E = pd.read_pickle(f"./results/english/df_aucs{suffix}.pkl")
DF_E["language"] = "english"
DF_AUC = pd.concat([DF_S, DF_E])
del DF_S
del DF_E


# ---Trial metric distributions and test vs. gap AUC's---
TITLE_SIZE = 18
LABEL_SIZE = 15
TICK_SIZE = 13
LEGEND_SIZE = 13

YLIMS = (-0.05, 1.05)

BOX_WIDTH = 0.6
LINE_WIDTH = 0.7
FLIER_SIZE = 2


# Skip Figure 5 (this is covered by table 3)


# Table 3: Train and test precision@1 performance across all embeddings spaces and seeds.
print("\nTable 3: Train and test precision@1 performance across all embeddings spaces and seeds.")
# Train word overall p@1 across all embedding spaces, compare CSLS to CS
df_tbl = DF_PIPE[DF_PIPE.eval_type == 'train'].copy()
df_tbl['precision@1 CS'] = df_tbl['actual_translation_rank_cs'] == 1
df_tbl['precision@1 CSLS'] = df_tbl['actual_translation_rank_csls'] == 1
print(df_tbl.groupby(['language'])[['precision@1 CS', 'precision@1 CSLS']].mean())
#           precision@1 CS  precision@1 CSLS
# language                                  
# english         0.621574          0.615741
# swedish         0.579141          0.628984

# Test word overall p@1 across all embedding spaces, compare CSLS to CS
df_tbl = DF_PIPE[DF_PIPE.eval_type == 'test'].copy()
df_tbl['precision@1 CS'] = df_tbl['actual_translation_rank_cs'] == 1
df_tbl['precision@1 CSLS'] = df_tbl['actual_translation_rank_csls'] == 1
print(df_tbl.groupby(['language'])[['precision@1 CS', 'precision@1 CSLS']].mean())
#           precision@1 CS  precision@1 CSLS
# language                                  
# english         0.609643          0.603214
# swedish         0.551111          0.594444


# Figure 2: Distribution of AUCs across all embedding spaces and seeds for each source language
# Violin plot of AUC distributions by language

fig, ax = plt.subplots(figsize = (6, 3))

vp = sns.violinplot(
    data = DF_AUC,
    x = "auc",
    y = "language", 
    hue = "language",
    order = ["swedish", "english"],
    hue_order = ["swedish", "english"],
    orient = 'h',
    ax = ax,
    palette = {"swedish": BLUE, "english": ORANGE},
    inner = None,
    linewidth = 1,
    cut = 0,
    density_norm = "area",
    alpha = .6,
    legend = False)

for i, coll in enumerate(ax.collections):
    coll.set_clip_path(plt.Rectangle((-10, i), 20, 0.5, transform = ax.transData))

for i, lang in enumerate(["swedish", "english"]):
    d = DF_AUC[DF_AUC.language == lang].auc
    q25, med, q75 = np.percentile(d, [25, 50, 75])
    ax.hlines(i, q25, q75, color = "black", linewidth = 1.2, zorder = 5)
    ax.scatter(med, i, color = "white", s = 30, zorder = 6, edgecolor = "black", linewidth = 0.9)

ax.axvline(0.5, color = "black", linestyle = "--", linewidth = 1, alpha = .3)
ax.set_xlabel("AUC", fontsize = 13)
ax.set_ylabel("")
ax.set_xlim(.2, 1)
ax.set_ylim(-0.5, 1.5)
ax.tick_params(direction = "out", length = 3, width = 0.6, labelsize = 11)
ax.set_yticks([0, 1], labels = ["Swedish", "English"], fontsize = 11)
ax.tick_params(left = False, length = 3, width = 0.6)

plt.tight_layout()
plt.savefig(f"./analysis/plots/fig2_auc_distribution{suffix}.png")

# Percent of trials with > .5 AUC, per language
print("\nPercent of trials with > .5 AUC, per language")
DF_AUC["above_50"] = DF_AUC.auc > .5
print(DF_AUC.groupby("language").above_50.agg(["mean", "count"]))
#            mean  count
# language              
# english   0.960    400
# swedish   0.945    400

# Spearman correlation coefficient between Swedish and English experiment configuration AUCs.
# AUC per experiment configuration calculated as median AUC over 100 random seeds. 
print("\nSpearman correlation coefficient between Swedish and English experiment configuration AUCs.")
df_corr = DF_AUC.groupby(["language", "model_name", "vector_type"], as_index = False).auc.median()
df_corr = df_corr.pivot(index = ["model_name", "vector_type"], columns = ["language"], values = ['auc']).reset_index()
result = spearmanr(df_corr[("auc", "swedish")], df_corr[("auc", "english")])
print(f"Spearman's ρ = {result.statistic:.2f}, p = {result.pvalue:.3f}")
# Spearman's ρ = 0.20, p = 0.800 (However, I only have four paired embedding 
# representation x language direction observations, so this is not particularly interesting.


# Table 2: # Distribution of number of test words by number of trials (random seeds,
# total = 100) participated.
num_trials_per_word_src_word = DF_PIPE[DF_PIPE.eval_type.isin(['test'])][['language', 'random_seed', 'eval_type', 'src_word']].drop_duplicates().copy()
num_trials_per_word_src_word = num_trials_per_word_src_word.groupby(['language', 'eval_type', 'src_word'], as_index=False).random_seed.nunique().rename(columns = {'random_seed': 'num_random_seeds'})
result = num_trials_per_word_src_word.groupby(['language', 'num_random_seeds', 'eval_type']).src_word.nunique().unstack(['language', 'eval_type']).fillna(0).astype(int)
full_idx = pd.RangeIndex(result.index.min(), result.index.max() + 1, name = 'num_random_seeds')
result = result.reindex(full_idx, fill_value = 0)
result.loc["Total"] = result.sum(axis = 0)
print("\nTable 2: Distribution of number of test words by number of trials (random seeds, total = 100) participated.")
print(result)


# Figure 7: AUCs across all languages and embedding spaces
# Plot median AUC across random seeds for each model parameter configuration
DF_PLOT = DF_AUC.groupby(["src_language", "model_name", "vector_type", "metric"],
                         as_index = False).auc.median().copy()

DF_PLOT.src_language = DF_PLOT.src_language.str.title()
DF_PLOT.metric = DF_PLOT.metric.map({"neighbor_1_csls": "NN Similarity (CSLS)"})

DF_PLOT["model"] = DF_PLOT["model_name"]

fig, axes = plt.subplots(2, 1, figsize = (8, 8))
plt.subplots_adjust(hspace = 0.4, wspace = 0.3)

for row, metric in enumerate(DF_PLOT.metric.unique()):

    for col, language in enumerate(["Swedish", "English"]):
        ax = axes[col]

        df_plot = DF_PLOT[(DF_PLOT.metric == metric) & 
                          (DF_PLOT.src_language == language)].copy()
        df_plot = df_plot.pivot(index = "model", columns = "vector_type", values = "auc")
        df_plot = df_plot.reindex(columns = ["vector_zero", "vector_first", "vector_last", "vector_lastfour", "vector_sent"])
        sns.heatmap(
            df_plot, ax = ax, annot = True, fmt = ".3f",
            cmap = "RdYlGn", vmin = 0, vmax = 1.0,
            linewidths = 0.5, linecolor = "white",
            cbar_kws = {"shrink": 0.8}
        )

        ax.set_title(f"{language}", fontweight = "normal")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis = "both", length = 0)

fig.tight_layout()
plt.savefig(f"./analysis/plots/fig7_auc_heatmap{suffix}.png")

# Skip figure 8


# -----------------LOGISTIC REGRESSION------------------
# Run models for Swedish and English across regularization strengths.

reg_strengths = [.05, .1, .2, .5, 1, 2, 5, 10]

l_unaligned = []
for c in reg_strengths:
    # Run regularization sweep
    ms = run_model(DF_PIPE, "swedish", c)
    me = run_model(DF_PIPE, "english", c)
    l_unaligned.append([c, ms["auc"], me["auc"], ms["gap_retrieved_50"], me["gap_retrieved_50"]])



# Figure 10: Logistic regression results by L1 regularization parameter
def plot_lr_results(model_output: list, ax, title: str):
    DF_PLOT = pd.DataFrame([i[:5] for i in model_output], columns = [
        "c", "auc_s", "auc_e", "gap_retrieved_50_s", "gap_retrieved_50_e"
    ]).set_index("c")

    annot = DF_PLOT.copy().astype(object)
    for col in ["auc_s", "auc_e"]: annot[col] = DF_PLOT[col].map(lambda x: f'{x:.2f}')
    for col in ["gap_retrieved_50_s", "gap_retrieved_50_e"]:
        annot[col] = DF_PLOT[col].map(lambda x: f'{int(x)}')

    nice_labels = {
        "auc_s": "AUC\n(Swedish)",
        "auc_e": "AUC\n(English)",
        "gap_retrieved_50_s": "Gap words\nretrieved at p>.5\n(Swedish)",
        "gap_retrieved_50_e": "Gap words\nretrieved at p>.5\n(English)"
    }

    sns.heatmap(DF_PLOT, annot = annot, fmt = "", cmap = ["white"], linewidths = 0.8,
                linecolor = "black", cbar = False, ax = ax,
                annot_kws = {"fontsize": 11, "color": "black"})

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticklabels([nice_labels[c] for c in DF_PLOT.columns], fontsize = 9, ha = "center")
    ax.set_yticklabels([f"{v:.2f}" for v in DF_PLOT.index], rotation = 0, fontsize = 11)

    ax.set_title(title, fontsize = 11, fontweight = "bold", pad = 10)
    ax.set_ylabel("C", fontsize = 11, fontweight = "bold")
    ax.set_xlabel("")

fig, ax = plt.subplots(figsize = (12, 3))
plot_lr_results(l_unaligned, ax, "Unaligned embedding spaces")
plt.savefig(f"./analysis/plots/fig10_logistic_regression_by_c{suffix}.png")


# Figure 3: Logistic classifier outputs in Swedish and English 
def plot_lr_pair(model_output_s, model_output_e, savepath = None):
    fig, axes = plt.subplots(1, 2, figsize = (12, 3.5), sharex = True, sharey = True)
    fig.subplots_adjust(wspace = 0.3)

    y_max = 0

    for ax, (lang, model_output, color) in zip(axes,
        [("Swedish", model_output_s, BLUE), ("English", model_output_e, ORANGE)]
    ):
        df = model_output["df_model"]
        x_gap = df.loc[df.eval_type == "gap", "prob"].values
        x_test = df.loc[df.eval_type == "test", "prob"].values

        sns.histplot(x_gap, bins = 30, stat = "density", alpha = 0.25,
                     color = color, edgecolor = "none", ax = ax)
        sns.histplot(x_test, bins = 30, stat = "density", alpha = 0.2,
                     color = GRAY, edgecolor = "none", ax = ax)
        sns.kdeplot(x_gap, linewidth = 1.8,
                    label = f"Gap words (n = {len(x_gap)})", color = color, ax = ax)
        sns.kdeplot(x_test, linewidth = 1.8,
                    label = f"Non-gap words (n = {len(x_test)})", color = GRAY, ax = ax)

        ax.axvline(0.5, color = "#374151", linestyle = ":", linewidth = 1, alpha = 0.8, zorder = 0)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Predicted probability of gap word")
        ax.set_ylabel("Density")
        ax.set_title(f"{lang} (AUC = {model_output['auc']:.2f})", fontweight = "normal", pad = 10)
        ax.yaxis.grid(True, linestyle = "-", alpha = 0.3, linewidth = 0.5)
        ax.set_axisbelow(True)
        ax.tick_params(direction = "out", length = 3, width = 0.6, labelsize = 11)
        ax.legend(frameon = False, loc = "upper left", fontsize = 11)

        y_max = max(y_max, ax.get_ylim()[1])

    for ax in axes:
        ax.set_ylim(0, y_max)

    sns.despine()
    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi = 300)

    return fig, axes

m_s_un  = run_model(DF_PIPE, "swedish", CONFIG["c"])
m_e_un  = run_model(DF_PIPE, "english", CONFIG["c"])

fig2, axes2 = plot_lr_pair(m_s_un, m_e_un,
    savepath = f"./analysis/plots/fig3_lr_unaligned_embeddings{suffix}.png"
)


# Table X1: Logistic regression feature survival
def summarize_coefficients(model_output):
    coefs = pd.DataFrame(
        model_output["coefficients"],
        columns = model_output["predictors"]
    )

    summary = pd.DataFrame({
        "survival_rate": (coefs.abs() > 1e-8).mean(),
        "median_coefficient": coefs.median(),
        "mean_coefficient": coefs.mean(),
        "mean_abs_coefficient": coefs.abs().mean()
    })

    return summary

# Reuse m_s_un and m_e_un from before.
summary_s = summarize_coefficients(m_s_un)
summary_e = summarize_coefficients(m_e_un)

# Used to force a print of all columns.
with pd.option_context(
    "display.max_columns", None,
    "display.width", None,
    "display.expand_frame_repr", False,
):
    print("Swedish:")
    print(summary_s)
    print("\nEnglish:")
    print(summary_e)


# Figure 4: Precision and recall by different probabilities as thresholds.
def precision_recall_by_threshold(df_model, thresholds):
    y_true = (df_model['eval_type'] == 'gap').astype(int).values
    probs = df_model['prob'].values

    rows = []
    for p in thresholds:
        y_pred = (probs >= p).astype(int)

        # zero_division = 0 to avoid mathematically undefined division when the threshold
        # is so high that no words are predicted as gap words.
        precision = precision_score(y_true, y_pred, zero_division = 0)
        recall = recall_score(y_true, y_pred, zero_division = 0)

        rows.append({
            "p_threshold": p,
            "precision": precision,
            "recall": recall,
            "predicted_positive": y_pred.sum()
        })

    return pd.DataFrame(rows)

def plot_precision_recall_side_by_side(swedish_pr, english_pr):
    
    fig, axes = plt.subplots(nrows = 1, ncols = 2, figsize = (14, 5), sharey = True )

    for ax, pr_df, title in zip(axes, [swedish_pr, english_pr], ["Swedish", "English"]): 
        ax.plot(pr_df["p_threshold"], pr_df["precision"], label = "Precision")
        ax.plot(pr_df["p_threshold"], pr_df["recall"], label = "Recall")

        ax.axvline(0.5, linestyle = ":", linewidth = 1.5, color = "black")
        ax.set_xlim(0.0, 1.0)
        ax.set_title(title, fontsize = 11)
        ax.set_xlabel("Probability threshold", fontsize = 11)
        ax.tick_params(axis = "both", labelsize = 11)
        ax.grid(True)
        ax.legend(fontsize = 11)

    axes[0].set_ylabel("Score", fontsize = 11)

    plt.tight_layout()

# I added rounding to avoid that chance values are affected by floating-point precision
# (e.g. 0.50000000001 counting as > 0.5).
thresholds = np.round(np.arange(0.1, 1.0, 0.05), 2)

ms = run_model(DF_PIPE, "swedish", CONFIG["c"])
swedish_pr = precision_recall_by_threshold(ms["df_model"], thresholds)
swedish_pr["language"] = "swedish"

me = run_model(DF_PIPE, "english", CONFIG["c"])
english_pr = precision_recall_by_threshold(me["df_model"], thresholds)
english_pr["language"] = "english"

pr_table = pd.concat([swedish_pr, english_pr], ignore_index = True)

plot_precision_recall_side_by_side(swedish_pr, english_pr)
plt.savefig(f"./analysis/plots/fig4_precision_recall_by_prob_threshold{suffix}.png")


# Table X2: Gap word statistics.
def summarize_neighbors(df, language, vector_type):
    df = df[
        (df["language"] == language)
        & (df["vector_type"] == vector_type)
        & (df["eval_type"] == "gap")
    ]

    counts = (df.groupby(["src_word", "neighbor_1_word_csls"]).size().rename("count").reset_index())
    counts = counts.sort_values(["src_word", "count", "neighbor_1_word_csls"],
                                ascending = [True, False, True])

    summary = counts.drop_duplicates("src_word").copy()
    totals = df.groupby("src_word").size()
    summary["neighbor_frequency"] = (summary["count"] / summary["src_word"].map(totals))

    return summary[["src_word", "neighbor_1_word_csls", "neighbor_frequency"]]
swedish_neighbors = summarize_neighbors(DF_PIPE, "swedish", "vector_lastfour")
english_neighbors = summarize_neighbors(DF_PIPE, "english", "vector_sent")
# Reuse s and e from before
print("\nGap words and most frequently retrieved vector_lastfour neighbors (Swedish)")
model_output_s = run_model(DF_PIPE, "swedish", .1)
s = model_output_s["df_model"][["eval_type", "src_word", "prob"]]
s = s[s.eval_type == "gap"]
s = s.merge(swedish_neighbors, on = "src_word", how = "left")
print(s.sort_values("prob"))
print("\nGap words and most frequently retrieved vector_sent neighbors (English)")
model_output_e = run_model(DF_PIPE, "english", .1)
e = model_output_e["df_model"][["eval_type", "src_word", "prob"]]
e = e[e.eval_type == "gap"]
e = e.merge(english_neighbors, on = "src_word", how = "left")
print(e.sort_values("prob"))


# Figure 5: Distribution of train and test precision@1 performance
TITLE_SIZE = 18
LABEL_SIZE = 15
TICK_SIZE = 13
LEGEND_SIZE = 13

YLIMS = (-0.05, 1.05)

BOX_WIDTH = 0.6
LINE_WIDTH = 0.7
FLIER_SIZE = 2

# Train, test results only
DF_PLOT = DF_PIPE[~DF_PIPE.eval_type.str.contains('gap')].copy()
# Define precision @ 1
DF_PLOT["precision@1 CSLS"] = DF_PLOT["actual_translation_rank_csls"] == 1
# Mean precision @ 1 across all runs (model name / vector_type (n = 10), eval type (train,test n = 2), random seed (n = 100))
DF_PLOT = DF_PLOT.groupby(["language", "model_name", "vector_type", "eval_type", "random_seed"])["precision@1 CSLS"].mean().reset_index()

fig, axes = plt.subplots(2, 1, figsize = (8, 10), constrained_layout = False)
plt.subplots_adjust(
    hspace = 0.42,
    top = 0.92,
    bottom = 0.10,
    left = 0.12,
    right  =0.97
)

DF_PLOT.eval_type = DF_PLOT.eval_type.str.title()

for idx, (ax, language) in enumerate(zip(axes.flatten(), ["swedish", "english"])):

    df_plot = DF_PLOT[DF_PLOT.language == language].sort_values(["eval_type"], ascending = [False])

    sns.boxplot(
        data=df_plot,
        x = "model_name",
        y = "precision@1 CSLS",
        hue = "eval_type",
        palette = {"Train": TRAIN_COLOR, "Test": TEST_COLOR},
        ax = ax,
        linewidth = 0.7,
        fliersize = 2,
        width = 0.6,
        saturation = 0.9,
    )

    ax.set_title(f"{language.title()}", loc = "center", fontweight = "normal", size = TITLE_SIZE)
    ax.set_xlabel("")
    ax.set_ylabel("Precision@1 CSLS", size = LABEL_SIZE)
    ax.set_ylim(YLIMS)
    ax.tick_params(axis = "x", labelsize = TICK_SIZE, rotation = 45, length = 3)
    ax.tick_params(axis = "y", labelsize = TICK_SIZE, length = 3)
    ax.get_legend().remove()
    ax.yaxis.grid(True, linestyle = "-", alpha = 0.3, linewidth = 0.5)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()


fig.legend(
    handles, labels,
    loc = "upper right",
    bbox_to_anchor = (1, 0.94),
    title = "Split",
    frameon = False,
    title_fontsize = 15,
    fontsize = 12
)

plt.savefig(f"./analysis/plots/fig5_distributions_precisionat1{suffix}.png")


# Skip figure 9 (already covered by figure 7)


