#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GSE243013.h5ad から Geneformer 用のサブセットを作る。

- sub_cell_typeを約 16 の `state` に集約
- 患者バイアス抑制のため 1 患者 × 1 状態あたり最大 PER_PATIENT 細胞
- 摂動候補遺伝子が Geneformer 語彙に存在するかを確認

出力: geneformer_input/GSE243013_gf.h5ad
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import anndata as ad

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "GSE243013.h5ad"
OUTDIR = ROOT / "geneformer_input"
OUT = OUTDIR / "GSE243013_gf.h5ad"

TARGET = 60_000
PER_PATIENT = 300
SEED = 20260912

# sub_cell_type -> state
STATE_MAP: dict[str, str] = {}
for s in ["CD4T_Treg_CCR8"]:
    STATE_MAP[s] = "Treg_CCR8"
for s in ["CD4T_Treg_FOXP3", "CD4T_Treg_MKI67"]:
    STATE_MAP[s] = "Treg_other"
STATE_MAP["CD8T_terminal_Tex_LAYN"] = "Tex_terminal"
STATE_MAP["CD8T_Tex_CXCL13"] = "Tex_CXCL13"
for s in ["CD8T_Tem_GZMK+GZMH+", "CD8T_Tem_GZMK+NR4A1+"]:
    STATE_MAP[s] = "Teff_GZMK"
STATE_MAP["CD8T_Tm_IL7R"] = "Tem_IL7R"
STATE_MAP["CD8T_Trm_ZNF683"] = "Trm"
for s in ["NK_CD16hi_FGFBP2", "CD8T_NK-like_FGFBP2"]:
    STATE_MAP[s] = "NK_FGFBP2"
STATE_MAP["NK_CD16low_GZMK"] = "NK_GZMK"
for s in ["CD4T_Tn_CCR7", "CD4T_Tm_ANXA1", "CD4T_Tem_GZMA", "CD4T_Tm_XCL1"]:
    STATE_MAP[s] = "CD4_naive_mem"
for s in ["CD4T_Tfh_CXCL13", "CD4T_Th1-like_CXCL13"]:
    STATE_MAP[s] = "Tfh_CXCL13"
for s in ["T_gdT_TRDV1", "T_gdT_TRDV2", "CD8T_MAIT_KLRB1", "ILC3_KIT",
          "CD8T_ISG15", "CD8T_prf_MKI67"]:
    STATE_MAP[s] = "T_other"
for s in ["Bm_PDE4D", "Bm_TNFSF9", "Bm_TNF", "Bm_CD74", "Bm_MT2A", "Bm_FCRL4", "Bn_TCL1A"]:
    STATE_MAP[s] = "B_memory"
for s in ["Plasma_cell", "GCB_RGS13", "B_prf_MKI67"]:
    STATE_MAP[s] = "B_plasma_GCB"
for s in ["Mφ_VCAN", "Mφ_MARCO", "Mφ_FOLR2", "Mφ_FCGR3A", "Mφ_CXCL2", "Mφ_DNAJB1",
          "Mφ_S100A10", "Mφ_CXCL10", "Mφ_MKI67", "Mφ_ISG15", "Mφ_MMP9"]:
    STATE_MAP[s] = "Myeloid"
for s in ["cDC1_CLEC9A", "cDC2_CD1C", "pDC_LILRA4", "mDC_LAMP3", "Neu_FCGR3B", "Mast cell"]:
    STATE_MAP[s] = "DC_granulo"

GENES_SUPPRESSIVE = ["CCR8", "FOXP3", "IL2RA", "CTLA4", "TNFRSF4", "TNFRSF18", "IKZF2",
                     "PDCD1", "HAVCR2", "TIGIT", "LAG3", "ENTPD1", "LAYN", "TOX", "VSIR",
                     "IL10", "TGFB1", "NT5E", "CD274", "PDCD1LG2", "EBI3", "CXCL13"]
GENES_EFFECTOR = ["GZMK", "GZMB", "PRF1", "FGFBP2", "IL7R", "TCF7", "SELL",
                  "MS4A1", "CD79A", "CXCR5", "BCL6", "LAMP3", "CR2"]


def main() -> int:
    rng = np.random.default_rng(SEED)
    print(f"[1] 読み込み: {SRC}", flush=True)
    adata = ad.read_h5ad(SRC)
    print(f"    {adata.shape}  nnz={adata.X.nnz:,}", flush=True)

    obs = adata.obs
    states = obs["sub_cell_type"].astype(str).map(STATE_MAP)
    n_unmapped = int(states.isna().sum())
    if n_unmapped:
        print(f"[WARN] 未対応の sub_cell_type が {n_unmapped} 細胞: "
              f"{sorted(obs.loc[states.isna(), 'sub_cell_type'].unique())[:5]}", flush=True)
    obs["state"] = states.fillna("unmapped").astype(str)
    obs["_r"] = rng.random(len(obs))

    cap = obs.sort_values("_r").groupby(["state", "sampleID"], sort=False).head(PER_PATIENT)
    print(f"[2] 患者キャップ後: {len(cap):,} 細胞", flush=True)

    n_state = cap["state"].nunique()
    per_state = max(1, TARGET // max(n_state, 1))
    picked = []
    for st, grp in cap.groupby("state", sort=False):
        take = min(per_state, len(grp))
        picked.append(grp.sample(n=take, random_state=SEED))
    sel = pd.concat(picked).sort_index()
    print(f"[3] 層化サンプリング: {len(sel):,} 細胞（{per_state:,}/状態 × {n_state} 状態）", flush=True)

    sub = adata[sel.index].copy()
    del adata
    sub.obs["state"] = pd.Categorical(sub.obs["state"])
    if "_r" in sub.obs.columns:
        del sub.obs["_r"]          
    print(f"[4] サブセット: {sub.shape}  nnz={sub.X.nnz:,}", flush=True)
    print("--- state ごとの細胞数 ---")
    print(sub.obs["state"].value_counts().to_string(), flush=True)
    print("--- 検体数 / major_cell_type 内訳 ---", flush=True)
    print(f"    検体 {sub.obs['sampleID'].nunique()} / "
          f"{dict(sub.obs['major_cell_type'].value_counts())}", flush=True)
    print("--- pathological_response（検体数）---", flush=True)
    print(sub.obs.groupby("pathological_response", observed=True)["sampleID"].nunique().to_string(), flush=True)

    # --- 遺伝子語彙チェック ---
    target_genes = GENES_SUPPRESSIVE + GENES_EFFECTOR
    ensg = sub.var["ensembl_id"]
    sym2ensg = {s: ensg.iloc[i] for i, s in enumerate(sub.var.index)}
    present_ensg = set(ensg.dropna().astype(str))
    vocab = {}
    try:
        import pickle
        td = pickle.load(open(Path.home() /
            "workspace/research/Geneformer/geneformer_hf/geneformer/token_dictionary_gc104M.pkl", "rb"))
        vocab = set(td.keys())
    except Exception as e:
        print(f"[WARN] token dictionary 読み込み失敗: {e}", flush=True)

    rows = []
    for g in target_genes:
        e = sym2ensg.get(g)
        rows.append({
            "gene": g, "ensembl_id": e,
            "in_var": bool(pd.notna(e)),
            "in_vocab": bool(e is not None and pd.notna(e) and str(e) in vocab),
            "group": "suppressive" if g in GENES_SUPPRESSIVE else "effector",
        })
    chk = pd.DataFrame(rows)
    OUTDIR.mkdir(exist_ok=True)
    chk.to_csv(OUTDIR / "gene_vocab_check.csv", index=False)
    print("\n[5] 摂動候補遺伝子の語彙チェック", flush=True)
    print(chk.to_string(index=False), flush=True)
    n_ok = int(chk["in_vocab"].sum())
    print(f"\n    Geneformer 語彙に存在: {n_ok}/{len(chk)}", flush=True)
    bad = chk.loc[~chk["in_vocab"], "gene"].tolist()
    if bad:
        print(f"    !! 語彙に無い遺伝子（除外が必要）: {bad}", flush=True)

    sub.write_h5ad(OUT, compression="lzf")
    print(f"\n[6] 書き出し: {OUT}  {OUT.stat().st_size/2**20:.1f} MiB", flush=True)
    (OUTDIR / "subset_summary.json").write_text(json.dumps({
        "source": str(SRC.name), "n_cells": int(sub.n_obs), "n_genes": int(sub.n_vars),
        "nnz": int(sub.X.nnz), "n_samples": int(sub.obs["sampleID"].nunique()),
        "n_states": int(sub.obs["state"].nunique()),
        "target_per_state": per_state, "per_patient_cap": PER_PATIENT, "seed": SEED,
        "state_counts": {k: int(v) for k, v in sub.obs["state"].value_counts().items()},
        "genes_ok": n_ok, "genes_missing": bad,
        "built_utc": pd.Timestamp.utcnow().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())