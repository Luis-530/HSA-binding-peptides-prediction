#!/usr/bin/env python3
"""15-extract-nanobody-negatives.py — 从 ANDD 数据集提取非 HSA 纳米抗体作为负样本。

策略:
  1. 从 ANDD 数据集筛选抗原不为 HSA/Albumin 的纳米抗体
  2. 这些纳米抗体与其他抗原结合，可视为"不与 HSA 结合"
  3. 作为硬负样本，与 HSA 正样本一起训练

筛选条件:
  - Ab_or_Nano = "Nanobody/VHH"
  - Ag_Name 不包含 albumin/hsa/serum albumin
  - 序列长度 100-150 aa (典型纳米抗体)
  - 标准氨基酸 ≥ 90%

输出:
  - hsa_data/dataset/hsa_peptides_with_nanobody.csv
    包含: 171 HSA 正样本 + 筛选的纳米抗体负样本

运行:
  python 15-extract-nanobody-negatives.py
"""
import csv, re
from pathlib import Path
import pandas as pd
import numpy as np

ANDD_FILE = Path("nanobody_data/Antibody and Nanobody Design Dataset (ANDD)_v2.xlsx")
HSA_FILE  = Path("hsa_data/dataset/hsa_peptides_labeled.csv")
OUT_FILE  = Path("hsa_data/dataset/hsa_with_nanobody_negatives.csv")

HSA_KEYWORDS = ["albumin", "serum albumin", "hsa", "p02768"]
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# HSA 受体序列 (UniProt P02768)
HSA_SEQ = (
    "DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKS"
    "LHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHD"
    "NEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASS"
    "AKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDR"
    "ADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAE"
    "AKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQ"
    "NLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCA"
    "EDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALEVDETYVPKEFNAETFTFHADI"
    "CTLSEKERQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVA"
    "ASQAALGL"
)


def is_hsa_related(antigen_name: str) -> bool:
    """检查抗原是否与 HSA 相关。"""
    if pd.isna(antigen_name):
        return False
    name_lower = str(antigen_name).lower()
    return any(kw in name_lower for kw in HSA_KEYWORDS)


def std_aa_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in STANDARD_AA) / len(seq)


def clean_seq(seq) -> str:
    if pd.isna(seq):
        return ""
    return re.sub(r"[^A-Z]", "", str(seq).upper())


def main():
    print("=" * 60)
    print("从 ANDD 数据集提取纳米抗体负样本")
    print("=" * 60)

    # 1. 检查 ANDD 文件
    if not ANDD_FILE.exists():
        print(f"[!] 未找到 {ANDD_FILE}")
        print("请确保已下载 ANDD 数据集到 nanobody_data/ 目录")
        return

    print(f"[加载] {ANDD_FILE}...")
    df = pd.read_excel(ANDD_FILE)
    print(f"[完成] 总记录数: {len(df)}")

    # 2. 筛选纳米抗体
    nanobody_df = df[df["Ab_or_Nano"] == "Nanobody/VHH"].copy()
    print(f"[筛选] 纳米抗体 (VHH): {len(nanobody_df)} 条")

    # 3. 排除 HSA 相关
    nanobody_df["is_hsa"] = nanobody_df["Ag_Name"].apply(is_hsa_related)
    non_hsa_df = nanobody_df[~nanobody_df["is_hsa"]].copy()
    print(f"[筛选] 非 HSA 抗原: {len(non_hsa_df)} 条")

    # 4. 清理序列
    # 查找重链序列列 (名称包含 'H_Chain' 和 'AA')
    h_col_candidates = [c for c in non_hsa_df.columns if "H_Chain" in c and "AA" in c]
    if not h_col_candidates:
        print("[!] 未找到重链序列列")
        print("可用列:", [c for c in non_hsa_df.columns if "Chain" in c or "seq" in c.lower()])
        return

    h_col = h_col_candidates[0]
    print(f"[信息] 重链序列列: {h_col}")

    non_hsa_df["clean_seq"] = non_hsa_df[h_col].apply(clean_seq)
    non_hsa_df["seq_len"] = non_hsa_df["clean_seq"].apply(len)
    non_hsa_df["std_ratio"] = non_hsa_df["clean_seq"].apply(std_aa_ratio)

    # 5. QC 过滤
    qc_df = non_hsa_df[
        (non_hsa_df["seq_len"] >= 100) &      # 纳米抗体最小长度
        (non_hsa_df["seq_len"] <= 150) &      # 纳米抗体最大长度
        (non_hsa_df["std_ratio"] >= 0.90)     # 标准氨基酸比例
    ].copy()

    print(f"[QC后] 长度 100-150 aa, 标准AA≥90%: {len(qc_df)} 条")

    # 6. 去重 (按序列)
    qc_df = qc_df.drop_duplicates(subset=["clean_seq"], keep="first")
    print(f"[去重后] 唯一序列: {len(qc_df)} 条")

    # 7. 抗原分布统计
    print(f"\n[抗原分布Top10]:")
    print(qc_df["Ag_Name"].value_counts().head(10))

    # 8. 采样策略: 多样化选择
    # 从每种抗原类型采样，保证多样性
    N_SAMPLES = 200  # 选择 200 条负样本

    # 先按抗原分组采样
    samples_per_ag = 5
    selected = []

    for ag_name, group in qc_df.groupby("Ag_Name"):
        if len(group) >= samples_per_ag:
            selected.extend(group.sample(samples_per_ag, random_state=42).index.tolist())
        else:
            selected.extend(group.index.tolist())

    # 如果不够，随机补充
    if len(selected) < N_SAMPLES:
        remaining = qc_df[~qc_df.index.isin(selected)]
        n_needed = N_SAMPLES - len(selected)
        additional = remaining.sample(min(n_needed, len(remaining)), random_state=42).index.tolist()
        selected.extend(additional)

    selected_df = qc_df.loc[selected].copy()
    print(f"\n[采样] 选择 {len(selected_df)} 条作为负样本")

    # 9. 加载 HSA 正样本
    print(f"\n[加载] HSA 正样本...")
    if not HSA_FILE.exists():
        print(f"[!] 未找到 {HSA_FILE}")
        print("请先运行 12-process-negative-data.py")
        return

    hsa_df = pd.read_csv(HSA_FILE)
    hsa_pos = hsa_df[hsa_df["label"] == 1].copy()
    print(f"[完成] HSA 正样本: {len(hsa_pos)} 条")

    # 10. 合并数据
    # HSA 数据字段
    hsa_records = []
    for _, row in hsa_pos.iterrows():
        hsa_records.append({
            "pdb_id": row["pdb_id"],
            "chain_type": "peptide",  # 原始是肽
            "sequence": row["peptide_seq"],
            "length": int(row["peptide_len"]),
            "receptor_seq": row["receptor_seq"],
            "antigen": "HSA",
            "label": 1,
            "source": row["source"],
        })

    # 纳米抗体负样本字段
    nb_records = []
    for _, row in selected_df.iterrows():
        nb_records.append({
            "pdb_id": row["PDB_ID"] if pd.notna(row["PDB_ID"]) else f"ANDD_{row.name}",
            "chain_type": "nanobody",  # 标记为纳米抗体
            "sequence": row["clean_seq"],
            "length": int(row["seq_len"]),
            "receptor_seq": HSA_SEQ,     # 与 HSA 配对
            "antigen": row["Ag_Name"] if pd.notna(row["Ag_Name"]) else "unknown",
            "label": 0,                   # 负样本 (不与 HSA 结合)
            "source": "ANDD_non_HSA_nanobody",
        })

    # 合并
    combined = hsa_records + nb_records
    print(f"\n[合并] 总计: {len(combined)} 条")
    print(f"       正样本 (HSA结合肽): {len(hsa_records)}")
    print(f"       负样本 (非HSA纳米抗体): {len(nb_records)}")

    # 11. 写入 CSV
    fields = ["pdb_id", "chain_type", "sequence", "length", "receptor_seq", "antigen", "label", "source"]
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in combined:
            w.writerow(r)

    print(f"\n[保存] {OUT_FILE}")

    # 12. 统计
    lens_pos = [r["length"] for r in hsa_records]
    lens_neg = [r["length"] for r in nb_records]

    print(f"\n[长度分布]:")
    print(f"  正样本 (肽): min={min(lens_pos)}, max={max(lens_pos)}, avg={sum(lens_pos)/len(lens_pos):.1f}")
    print(f"  负样本 (纳米抗体): min={min(lens_neg)}, max={max(lens_neg)}, avg={sum(lens_neg)/len(lens_neg):.1f}")

    print("\n[完成] 数据集准备完毕！")
    print("下一步: 运行 16-train-with-nanobody.py 进行训练")


if __name__ == "__main__":
    main()
