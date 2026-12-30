from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None


INPUT_FILES = {
    "Treg_to_Teff": Path(
        "goal_state_shift_treg_to_teff_goal_state_allgenes_v2.csv"
    ),
    "Tex_terminal_to_Tem": Path(
        "goal_state_shift_texterm_to_tem_goal_state_allgenes_v2.csv"
    ),
}

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M")

OUTPUT_DIR = Path("volcano_plots")
OUTPUT_DIR.mkdir(exist_ok=True)

SUPPLEMENT_DIR = Path("supplemental_tables")
SUPPLEMENT_DIR.mkdir(exist_ok=True)

FDR_THRESHOLD = 0.05
FDR_FLOOR = 1e-300

EXTRA_LABELS = {
    "Treg_to_Teff": ["GZMK"],
    "Tex_terminal_to_Tem": ["KIR2DL4"],
}

NEGATIVE_SHIFT_HIGHLIGHTS = {
    "Treg_to_Teff": ["GZMK", "CCL5"],
    "Tex_terminal_to_Tem": ["CD8A", "CCL5", "IL7R"],
}

LABEL_OFFSETS = {
    ("Treg_to_Teff", "BATF"): (-18, 14),
    ("Treg_to_Teff", "CTLA4"): (18, -14),
}


def make_volcano_plot(csv_path, pair_name):
    df = pd.read_csv(csv_path)

    required = [
        "Gene_name",
        "Shift_to_goal_end",
        "Goal_end_FDR",
        "N_Detections",
    ]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path}: 列がありません: {missing}")

    numeric_cols = [
        "Shift_to_goal_end",
        "Goal_end_vs_random_pval",
        "Goal_end_FDR",
        "N_Detections",
        "Sig",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=[
            "Gene_name",
            "Shift_to_goal_end",
            "Goal_end_FDR",
            "N_Detections",
        ]
    ).copy()
    df = df[df["N_Detections"] > 0].copy()

    df["neg_log10_FDR"] = -np.log10(
        df["Goal_end_FDR"].clip(lower=FDR_FLOOR)
    )
    significant = df["Goal_end_FDR"] < FDR_THRESHOLD
    df["Significant"] = significant
    df["Abs_Shift"] = df["Shift_to_goal_end"].abs()

    # 1) FDR上位6遺伝子
    top_fdr = (
        df[significant]
        .sort_values(
            ["Goal_end_FDR", "Shift_to_goal_end"],
            ascending=[True, False],
        )
        .head(6)
    )

    # 2) 10 < N_Detections <= 50 の有意遺伝子から絶対Shift上位2個
    mid_detection = df[
        significant
        & (df["N_Detections"] > 10)
        & (df["N_Detections"] <= 50)
    ]

    extra_shift = (
        mid_detection[
            ~mid_detection.index.isin(top_fdr.index)
        ]
        .sort_values("Abs_Shift", ascending=False)
        .head(2)
    )

    labels = pd.concat([top_fdr, extra_shift])

    # 個別に追加したい遺伝子もラベル対象に
    extra_names = EXTRA_LABELS.get(pair_name, [])
    if extra_names:
        manual_labels = df[df["Gene_name"].isin(extra_names)]
        labels = pd.concat([labels, manual_labels])

    labels = labels.drop_duplicates(subset="Gene_name")

    fig, ax = plt.subplots(figsize=(10, 7))

    # 非有意遺伝子は灰色
    nonsig = df[~significant]
    ax.scatter(
        nonsig["Shift_to_goal_end"],
        nonsig["neg_log10_FDR"],
        s=18,
        color="gray",
        alpha=0.55,
        edgecolors="none",
        label=f"FDR ≥ {FDR_THRESHOLD}",
        zorder=1,
    )

    # 有意遺伝子をN_Detectionsで色分け
    significant_bins = [
        {
            "mask": significant & (df["N_Detections"] <= 10),
            "color": "grey",
            "label": "FDR < 0.05, N ≤ 10",
        },
        {
            "mask": (
                significant
                & (df["N_Detections"] > 10)
                & (df["N_Detections"] <= 50)
            ),
            "color": "blue",
            "label": "FDR < 0.05, 10 < N ≤ 50",
        },
        {
            "mask": significant & (df["N_Detections"] > 50),
            "color": "red",
            "label": "FDR < 0.05, N > 50",
        },
    ]

    for category in significant_bins:
        points = df[category["mask"]]
        if points.empty:
            continue

        ax.scatter(
            points["Shift_to_goal_end"],
            points["neg_log10_FDR"],
            s=18,
            color=category["color"],
            alpha=0.75,
            edgecolors="none",
            label=category["label"],
            zorder=2,
        )

    # 選定した遺伝子名を表示
    texts = []
    for _, row in labels.iterrows():
        gene_name = str(row["Gene_name"])
        offset = LABEL_OFFSETS.get((pair_name, gene_name), (4, 5))

        annotation = ax.annotate(
            gene_name,
            (row["Shift_to_goal_end"], row["neg_log10_FDR"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            arrowprops={
                "arrowstyle": "-",
                "color": "0.45",
                "lw": 0.6,
            },
            zorder=5,
        )
        texts.append(annotation)

    if adjust_text is not None and texts:
        adjust_text(
            texts,
            ax=ax,
            arrowprops={"arrowstyle": "-", "color": "0.45", "lw": 0.6},
        )

    ax.axhline(
        -np.log10(FDR_THRESHOLD),
        color="black",
        linestyle="--",
        linewidth=1,
    )
    ax.axvline(0, color="black", linestyle=":", linewidth=1)

    ax.set_xlabel("Shift to goal state")
    ax.set_ylabel("-log10(FDR)")
    ax.set_title(pair_name)

    ax.set_ylim(top=df["neg_log10_FDR"].max() + 15)

    if pair_name == "Tex_terminal_to_Tem":
        legend_loc = "lower right"
        legend_anchor = (0.98, 0.10)
    else:
        legend_loc = "upper left"
        legend_anchor = (0.02, 0.98)

    ax.legend(
        loc=legend_loc,
        bbox_to_anchor=legend_anchor,
        frameon=True,
        facecolor="white",
        edgecolor="lightgray",
        framealpha=0.9,
        title="FDR, N",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"{RUN_TIMESTAMP}_{pair_name}_volcano_labeled.png"
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    rank_columns = [
        "Gene_name",
        "Ensembl_ID",
        "Shift_to_goal_end",
        "Goal_end_vs_random_pval",
        "Goal_end_FDR",
        "N_Detections",
        "Sig",
    ]
    rank_columns = [col for col in rank_columns if col in df.columns]

    ranked = df.sort_values("Shift_to_goal_end", ascending=False).copy()
    ranked.insert(0, "Shift_rank", range(1, len(ranked) + 1))

    table_path = (
        SUPPLEMENT_DIR
        / f"{RUN_TIMESTAMP}_{pair_name}_all_gene_shift_rank.csv"
    )
    ranked[["Shift_rank"] + rank_columns].to_csv(table_path, index=False)

    print(f"\n[{pair_name}]")
    print(f"Plot saved: {output_path}")
    print(f"Ranking table saved: {table_path}")
    print("Labeled genes:")
    print(
        labels[
            [
                "Gene_name",
                "Shift_to_goal_end",
                "Goal_end_FDR",
                "N_Detections",
            ]
        ].to_string(index=False)
    )
    print("Outlined negative-shift genes:")


for pair_name, csv_path in INPUT_FILES.items():
    if csv_path.exists():
        make_volcano_plot(csv_path, pair_name)
    else:
        print(f"[Skip] CSV not found: {csv_path}")
