#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Geneformer V2 でtokenizeする。

入力: geneformer_input/GSE243013_gf.h5ad
出力: geneformer_input/tokenized/GSE243013_gf.dataset

"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GF_ROOT = os.environ.get("GENEFORMER_DIR",
                         str(Path.home() / "workspace/research/Geneformer/geneformer_hf"))
MODEL_NAME = os.environ.get("GENEFORMER_MODEL", "Geneformer-V2-104M")
MODEL_DIR = Path(GF_ROOT) / MODEL_NAME

IN_H5AD = ROOT / "geneformer_input" / "GSE243013_gf.h5ad"
TOKEN_DIR = ROOT / "geneformer_input" / "tokenized"
PREFIX = "GSE243013_gf"
CARRY = ["sampleID", "major_cell_type", "sub_cell_type", "state",
         "pathological_response", "cancer_type"]

os.environ["WANDB_DISABLED"] = "true"


def main() -> int:
    if not IN_H5AD.exists():
        raise SystemExit(f"入力がありません: {IN_H5AD}（先に 01 を実行）")
    if not MODEL_DIR.is_dir():
        raise SystemExit(f"モデルが見つかりません: {MODEL_DIR}")

    print(f"[1] 入力: {IN_H5AD}", flush=True)
    a = ad.read_h5ad(IN_H5AD)
    print(f"    {a.shape}  var['ensembl_id'] 欠損 {int(a.var['ensembl_id'].isna().sum())}", flush=True)

    # --- Geneformer が使える遺伝子だけ残す ---
    # V2 は var index が Ensembl ID であり、かつtoken dictionaryに含まれること が前提。
    tok_dict = pickle.load(open(
        Path(GF_ROOT) / "geneformer" / "token_dictionary_gc104M.pkl", "rb"))
    vocab = set(tok_dict.keys())
    ensg = a.var["ensembl_id"].astype("string")
    keep = ensg.notna() & ensg.isin(vocab)
    print(f"[2] 遺伝子フィルタ: ENSG 解決 {int(ensg.notna().sum()):,} / 語彙内 {int(keep.sum()):,}"
          f" / 全 {a.n_vars:,} → 除去 {int((~keep).sum()):,}", flush=True)
    a = a[:, keep.to_numpy()].copy()
    a.var_names = a.var["ensembl_id"].astype(str)
    a.var_names_make_unique()

    a.var.index.name = None
    a.obs.index.name = None
    if "n_counts" not in a.obs:
        a.obs["n_counts"] = a.obs["total_counts"].astype(float)
    if "filter_pass" not in a.obs:
        a.obs["filter_pass"] = 1
    obs_ok = bool(a.obs["n_counts"].notna().all() and (a.obs["n_counts"] > 0).all())
    print(f"[3] n_counts 設定: OK={obs_ok}  filter_pass=1 を付与  → {a.shape}", flush=True)

    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    in_dir = ROOT / "geneformer_input" / "_tokenizer_in"
    in_dir.mkdir(exist_ok=True)
    tmp = in_dir / f"{PREFIX}.h5ad"
    a.write_h5ad(tmp, compression="lzf")
    print(f"[3] tokenizer 入力: {tmp}  {tmp.stat().st_size/2**20:.1f} MiB", flush=True)
    del a

    from geneformer import TranscriptomeTokenizer
    tk = TranscriptomeTokenizer(
        custom_attr_name_dict={c: c for c in CARRY},
        nproc=int(os.environ.get("GF_NPROC", "4")),
        chunk_size=512,
        model_version="V2",
        use_h5ad_index=True,
    )
    print("[4] tokenize 実行中...", flush=True)
    tk.tokenize_data(
        data_directory=str(in_dir),
        output_directory=str(TOKEN_DIR),
        output_prefix=PREFIX,
        file_format="h5ad",
    )

    ds = TOKEN_DIR / f"{PREFIX}.dataset"
    if not ds.exists():
        print("!! dataset が生成されませんでした", flush=True)
        return 1
    import datasets
    tok = datasets.load_from_disk(str(ds))
    lens = np.array(tok["length"])
    print(f"[5] 完了: {ds}", flush=True)
    print(f"    {tok}", flush=True)
    print(f"    トークン長: 中央値 {int(np.median(lens))} / 平均 {lens.mean():.0f} / "
          f"最大 {lens.max()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())