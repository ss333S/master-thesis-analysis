#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GSE243013 の MTXから h5ad を構築する。
出力:
  data/GSE243013/GSE243013.h5ad 
  data/GSE243013/GSE243013_metadata.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

HERE = Path(__file__).resolve().parent          # data/GSE243013/scripts
ROOT = HERE.parent                              # data/GSE243013
RAW = ROOT / "raw"
MTX = RAW / "GSE243013_NSCLC_immune_scRNA_counts.mtx.gz"
OUT = ROOT / "GSE243013.h5ad"
CHUNK = 5_000_000
GF_DICT = Path.home() / "/geneformer/gene_name_id_dict_gc104M.pkl"


def main() -> int:
    t0 = time.time()
    # ---- ヘッダ ----
    import gzip
    with gzip.open(MTX, "rt") as f:
        f.readline(); f.readline()
        n_cells, n_genes, nnz = (int(x) for x in f.readline().split())
    print(f"[1] MTX ヘッダ: {n_cells:,} 細胞 × {n_genes:,} 遺伝子  nnz={nnz:,}", flush=True)

    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.int32)
    offset = np.zeros(n_cells, dtype=np.int64)      
    print(f"[2] 出力配列を確保: {indices.nbytes/2**30:.1f} + {data.nbytes/2**30:.1f} GiB", flush=True)


    written = 0
    nchunk = 0
    counts = np.zeros(n_cells, dtype=np.int64)
    prev_cell = 0
    reader = pd.read_csv(MTX, sep=" ", skiprows=3, header=None,
                         names=["cell", "gene", "val"],
                         dtype={"cell": np.int32, "gene": np.int32, "val": np.float32},
                         chunksize=CHUNK, engine="c")
    for chunk in reader:
        chunk = chunk.dropna()
        if len(chunk) == 0:
            continue
        if written + len(chunk) > nnz:           
            chunk = chunk.iloc[: nnz - written]
        if nchunk == 0:
            print(f"    最初の行: cell={int(chunk['cell'].iloc[0])} "
                  f"gene={int(chunk['gene'].iloc[0])} val={float(chunk['val'].iloc[0])}",
                  flush=True)
        cells = chunk["cell"].to_numpy(dtype=np.int64) - 1

        if np.any(np.diff(cells) < 0) or cells[0] < prev_cell:
            print(f"!! 行順がソートされていない（chunk {nchunk}）→ 順次書き込み不可", flush=True)
            return 1
        prev_cell = int(cells[-1])
        n = len(chunk)
        sl = slice(written, written + n)
        indices[sl] = chunk["gene"].to_numpy(dtype=np.int32) - 1
        data[sl] = chunk["val"].to_numpy(dtype=np.float32).astype(np.int32)
        counts += np.bincount(cells, minlength=n_cells)
        written += n
        nchunk += 1
        if nchunk % 20 == 0 or written >= nnz:
            print(f"    {written:,}/{nnz:,} ({100*written/nnz:5.1f}%)  "
                  f"{time.time()-t0:6.1f}s", flush=True)
    if written != nnz:
        print(f"!! nnz 不一致: 読込 {written:,} / ヘッダ {nnz:,}", flush=True)
        return 1
    print(f"[3] 読み込み完了: {written:,} エントリ  {time.time()-t0:.1f}s", flush=True)

    indptr = np.empty(n_cells + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    del counts
    assert indptr[-1] == nnz, (indptr[-1], nnz)

    X = sp.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes))
    print(f"[4] CSR 構築: shape={X.shape}  nnz={X.nnz:,}  "
          f"メモリ≈{(X.data.nbytes + X.indices.nbytes)/2**30:.1f} GiB", flush=True)

    _meta_qc = pd.read_csv(RAW / "GSE243013_NSCLC_immune_scRNA_metadata.csv.gz",
                           usecols=["cellID", "total_counts", "n_genes"], low_memory=False)
    rng = np.random.default_rng(0)
    ix = np.sort(rng.choice(n_cells, 20_000, replace=False))
    sums = np.asarray(X[ix].sum(axis=1)).ravel()
    tc = _meta_qc["total_counts"].to_numpy()[ix]
    frac = float(np.mean(np.isclose(sums, tc)))
    nnz_ok = float(np.mean(np.diff(X.indptr)[ix] == _meta_qc["n_genes"].to_numpy()[ix]))
    print(f"[4b] 自己検証: 行和 vs total_counts 一致率 {frac*100:.2f}%  "
          f"/ nnz/行 vs n_genes {nnz_ok*100:.2f}%", flush=True)
    if frac < 0.999:
        print("!! 行和が一致しない（scatter の位置計算が誤っている可能性）→ 中止", flush=True)
        return 1

    # ---- obs / var ----
    meta = pd.read_csv(RAW / "GSE243013_NSCLC_immune_scRNA_metadata.csv.gz", low_memory=False)
    bar = pd.read_csv(RAW / "GSE243013_barcodes.csv.gz")
    genes = pd.read_csv(RAW / "GSE243013_genes.csv.gz")
    assert len(meta) == n_cells and len(bar) == n_cells and len(genes) == n_genes, "行数不一致"
    same = (bar["barcode"].astype(str).to_numpy() == meta["cellID"].astype(str).to_numpy())
    print(f"[5] barcodes と metadata の順序一致: {same.mean()*100:.4f}%", flush=True)
    if not same.all():
        print("!! 順序が一致しない箇所あり → barcode で整列し直す")
        meta = meta.set_index("cellID").loc[bar["barcode"].astype(str)].reset_index()

    obs = meta.set_index(meta["cellID"].astype(str)).copy()
    obs.index.name = "cellID"
    var = pd.DataFrame(index=pd.Index(genes["geneSymbol"].astype(str), name="gene_symbol"))

    # Ensembl ID（Geneformer 用）を辞書から付与
    if GF_DICT.exists():
        g2i = pickle.load(open(GF_DICT, "rb"))
        var["ensembl_id"] = [g2i.get(s, None) for s in var.index]
        n_map = int(var["ensembl_id"].notna().sum())
        print(f"[6] symbol→ENSG 変換: {n_map:,}/{n_genes:,} ({100*n_map/n_genes:.1f}%)", flush=True)
    else:
        print("!! gene_name_id_dict が見つからない", flush=True)

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.uns["provenance"] = {
        "source": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243013/suppl/",
        "mtx": "GSE243013_NSCLC_immune_scRNA_counts.mtx.gz",
        "md5_mtx": (RAW / "GSE243013_NSCLC_immune_scRNA_counts.mtx.gz.md5").read_text().strip(),
        "paper": "Cell 188:3081-3096 (2025) / GSE243013",
        "note": "X は生カウント。MTX は cells × genes の行順ソート。",
        "built_utc": pd.Timestamp.utcnow().isoformat(),
    }
    adata.strings_to_categoricals()
    print(f"[7] AnnData: {adata.shape}  書き出し中...", flush=True)
    adata.write_h5ad(OUT, compression="lzf")
    size = OUT.stat().st_size / 2**30
    print(f"[8] 完了: {OUT}  {size:.2f} GiB  {time.time()-t0:.1f}s", flush=True)

    (ROOT / "GSE243013_metadata.json").write_text(json.dumps({
        "accession": "GSE243013",
        "paper": "Cell 188:3081-3096 (2025), neoadjuvant anti-PD-1 NSCLC scRNA/TCR",
        "n_cells": int(n_cells), "n_genes": int(n_genes), "nnz": int(nnz),
        "n_samples": int(meta["sampleID"].nunique()),
        "h5ad": str(OUT.name), "h5ad_size_gib": round(size, 2),
        "X": "raw integer counts (CSR)",
        "obs_keys": list(obs.columns),
        "var_keys": list(var.columns),
        "built_utc": pd.Timestamp.utcnow().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())