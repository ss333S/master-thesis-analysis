## GSE243013 — 術前抗 PD-1 療法を受けた NSCLC の腫瘍浸潤免疫細胞 scRNA/TCR-seq

- 取得日: 2026-09-12
- 出典: GEO `GSE243013` / 論文 Cell 188:3081–3096 (2025)（術前抗PD-1および化学療法を受けたNSCLC患者234人のデータ）

## 1. データの内容
- | 項目 | 値 |
- | 細胞数 | 1,254,749 |
- | 遺伝子数 | 31,831|
- | 検体数 | 243 |
- | 主要細胞型 | T/NK 766,574 / B 297,076 / Myeloid 191,099 |
- | サブタイプ | 51 |
- | 病理学的奏効 | pCR 85 / MPR 45 / non-MPR 112 / unknown 1 |
- | がん種 | LUSC 180 / LUAD 63 |
- | NMF（TIME） | 222 検体に group 1–5 を付与 |

## 2. 取得したファイル

- | ファイル | サイズ | md5 |
- | `GSE243013_NSCLC_immune_scRNA_counts.mtx.gz` | 6.63 GiB | `91f9f7a667390e0c2fa484851d65bbb5` |
- | `GSE243013_NSCLC_immune_scRNA_metadata.csv.gz` | 38.8 MiB | `680d04923457c6037448cb87a257acdf` |
- | `GSE243013_barcodes.csv.gz` | 6.4 MiB | `7deda6f192baefcf82dae74991af5ea7` |
- | `GSE243013_genes.csv.gz` | 112 KiB | `6bb2e523cac0b7dc75d81f4820d4eba7` |
- | `GSE243013_T_with_TCR_annotation.csv.gz` | 15.2 MiB | `4e4fbf268a8059f2cc7048d27dfe1bea` |
- | `GSE243013_UMAP_info.tar.gz` | 20.6 MiB | `5598199363a9ef501c271347a24782ad` |
- | `GSE243013_NMF_all_group_5.csv.gz` | 1.1 KiB | `f58d20b519681cf655783078998df89a` |
- 
- URL: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243013/suppl/`

## 3. h5ad（`GSE243013.h5ad`）

`scripts/00_build_h5ad.py` で構築。

- `obs`: `sampleID, cellID, n_genes, n_genes_by_counts, total_counts, total_counts_mt,
  pct_counts_mt, major_cell_type, sub_cell_type, total_counts_rb, pct_counts_rb, gender, age,
  smoking_history, cancer_type, pre_treatment_staging, anti-PD1_therapy, chemotherapy,
  targeted_therapy, cycles, pathological_response, pathological_response_rate, radiological_response`
- `var`: `gene_symbol`（index）+ `ensembl_id`（Geneformer 用に`gene_name_id_dict_gc104M.pkl` で変換）


## 4. 再現方法

- Geneformer実行環境 にしたがってGeneformerをインストール
- スクリプト内の環境依存パス を修正後、コードを以下にしたがって実行する 

```bash
- python scripts/00_build_h5ad.py
- python scripts/01_make_geneformer_input.py
- python scripts/02_tokenize.py
- python scripts/03_embed.py
- python scripts/04_finetune.py
- python scripts/05_isp_delete_all_genes.py
- python scripts/06_volcanoplot.py
```

## 5. 注意点

- `NMF_all_group_5.csv` の group 番号 → TIME サブタイプ対応はLiu et al論文 Supplementalを参照:
  1=TIME-NK / 2=TIME-BE / 3=TIME-Teff / 4=TIME-Treg / 5=TIME-Mye
- TCR アノテーションは T 細胞 434,458 細胞分のみ

## 6. 引用

> Liu, Zedao, et al. "A single-cell atlas reveals immune heterogeneity in anti-PD-1-treated non-small cell lung cancer."
> Cell 188.11 (2025): 3081-3096.

## 7. Geneformer実行環境

- Git commit: `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5`
- Python: `3.12.13`
- パッケージ: `geneformer 0.1.0`, `torch 2.14.1+cu130`, `transformers 4.46.0`, `datasets 5.0.1`, `anndata 0.13.4`, `scanpy 1.12.4`, `numpy 2.5.4`, `pandas 2.3.3`, `pyarrow 26.0.0`
- Geneformer V2-104M: `Geneformer/geneformer_hf/Geneformer-V2-104M/`（`model.safetensors` など）
- Token dictionary: `Geneformer/geneformer_hf/geneformer/token_dictionary_gc104M.pkl`
- Gene name–Ensembl dictionary: `Geneformer/geneformer_hf/geneformer/gene_name_id_dict_gc104M.pkl`

## 8. スクリプト内の環境依存パス

- `scripts/*.py` のうち、実行環境によって参照先が変わるパスは以下

- | ファイル | 環境依存の箇所 |
- | `00_build_h5ad.py` | Geneformer の gene name–Ensembl dictionary |
- | `01_make_geneformer_input.py` | ホームディレクトリ以下に固定された Geneformer token dictionary |
- | `02_tokenize.py`, `03_embed.py`, `04_finetune.py` | `GENEFORMER_DIR` / `GENEFORMER_MODEL`、またはホームディレクトリ以下の Geneformer 本体 |
- | `04_finetune.py`, `05_isp_delete_all_genes.py` | `GF_TOKENIZED` で入力パスを上書き可能。相対パスを指定すると実行時のカレントディレクトリに依存する。 |
- | `05_isp_delete_all_genes.py` | `TRAINED_MODEL_PATH.txt` に保存された学習済みモデルのパス |
- | `06_volcanoplot.py` | 入力 CSV と出力フォルダのパス |




