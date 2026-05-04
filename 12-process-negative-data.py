#!/usr/bin/env python3
"""12-process-negative-data.py — 整理手动标注的 HSA 非结合肽（阴性数据）。

输入:
  - additional_hsa_data/data-negative.csv  — 手动整理的阴性肽序列
  - additional_hsa_data/paper.json       — 来源文献映射
  - hsa_data/dataset/hsa_binding_peptides.csv  — 已有正样本

处理:
  1. QC 过滤（肽长 2-50 aa，标准氨基酸 ≥ 90%）
  2. 去重（与正样本、阴性样本内部均去重）
  3. 统一格式，添加 label 字段（1=结合，0=非结合）

输出:
  - hsa_data/dataset/hsa_peptides_labeled.csv  — 带标签的完整数据集
    字段: pdb_id, peptide_chain, peptide_len, receptor_len, peptide_seq,
          receptor_seq, source, source_url, label (1=结合, 0=非结合)
"""
import csv, json, re
from pathlib import Path
from collections import Counter

ADD_DIR   = Path("additional_hsa_data")
DATASET   = Path("hsa_data/dataset")
OUT_CSV   = DATASET / "hsa_peptides_labeled.csv"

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
HSA_LEN = len(HSA_SEQ)

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_PEP_LEN, MAX_PEP_LEN = 2, 50
MIN_STD_RATIO = 0.90


def std_aa_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in STANDARD_AA) / len(seq)


def clean_seq(seq: str) -> str:
    return re.sub(r"\s+", "", seq).upper()


def passes_qc(seq: str) -> bool:
    n = len(seq)
    if n < MIN_PEP_LEN or n > MAX_PEP_LEN:
        return False
    if std_aa_ratio(seq) < MIN_STD_RATIO:
        return False
    return True


def load_paper_map():
    pj = ADD_DIR / "paper.json"
    if pj.exists():
        with open(pj, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_positive_data():
    """加载已有的正样本数据。"""
    pos_path = DATASET / "hsa_binding_peptides.csv"
    if not pos_path.exists():
        print(f"[!] 未找到 {pos_path}")
        return []
    rows = []
    with open(pos_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "pdb_id":         r["pdb_id"],
                "peptide_chain":  r["peptide_chain"],
                "peptide_seq":    r["peptide_seq"],
                "peptide_len":    int(r["peptide_len"]),
                "receptor_seq":   r["receptor_seq"],
                "source":         r.get("source", "unknown"),
                "source_url":     r.get("source_url", ""),
                "label":          1,  # 正样本
            })
    return rows


def load_negative_data():
    """加载手动整理的阴性数据。"""
    neg_path = ADD_DIR / "data-negative.csv"
    if not neg_path.exists():
        print(f"[!] 未找到 {neg_path}")
        return []

    paper_map = load_paper_map()
    rows = []
    with open(neg_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seq = clean_seq(r["peptide_seq"])
            pid = r.get("paper_id", "")
            source_url = paper_map.get(pid, "")
            rows.append({
                "pdb_id":         r["peptide_chain"],  # 使用 peptide_chain 作为 ID
                "peptide_chain":  "A",
                "peptide_seq":    seq,
                "peptide_len":    len(seq),
                "receptor_seq":   HSA_SEQ,
                "source":         f"literature_paper{pid}_negative",
                "source_url":     source_url,
                "label":          0,  # 负样本
            })
    return rows


def main():
    print("=" * 50)
    print("整理 HSA 肽结合数据集（含阴性数据）")
    print("=" * 50)

    # 加载数据
    positives = load_positive_data()
    print(f"[正样本] 原始: {len(positives)} 条")

    negatives = load_negative_data()
    print(f"[负样本] 原始: {len(negatives)} 条")

    # QC 过滤
    pos_qc = [r for r in positives if passes_qc(r["peptide_seq"])]
    neg_qc = [r for r in negatives if passes_qc(r["peptide_seq"])]
    print(f"[QC后] 正样本: {len(pos_qc)} 条  负样本: {len(neg_qc)} 条")

    # 去重: 按肽序列去重（正负样本间也互斥）
    seen_seqs = set()
    unique_rows = []
    conflicts = []

    for r in pos_qc + neg_qc:
        seq = r["peptide_seq"]
        if seq in seen_seqs:
            # 检查是否是正负冲突
            existing = next((x for x in unique_rows if x["peptide_seq"] == seq), None)
            if existing and existing["label"] != r["label"]:
                conflicts.append((existing["pdb_id"], r["pdb_id"], seq[:30]))
            continue
        seen_seqs.add(seq)
        unique_rows.append(r)

    if conflicts:
        print(f"[!] 发现 {len(conflicts)} 条正负样本冲突（同一序列既结合又不结合）:")
        for eid, nid, seq in conflicts[:5]:
            print(f"    {eid} vs {nid}: {seq}...")

    # 统计
    n_pos = sum(1 for r in unique_rows if r["label"] == 1)
    n_neg = sum(1 for r in unique_rows if r["label"] == 0)
    print(f"\n[去重后] 总计: {len(unique_rows)} 条  (正样本: {n_pos}, 负样本: {n_neg})")

    # 写入 CSV
    fields = [
        "pdb_id", "peptide_chain", "peptide_len", "receptor_len",
        "peptide_seq", "receptor_seq", "source", "source_url", "label"
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in unique_rows:
            w.writerow({
                "pdb_id":         r["pdb_id"],
                "peptide_chain":  r["peptide_chain"],
                "peptide_len":    r["peptide_len"],
                "receptor_len":   HSA_LEN,
                "peptide_seq":    r["peptide_seq"],
                "receptor_seq":   r["receptor_seq"],
                "source":         r["source"],
                "source_url":     r["source_url"],
                "label":          r["label"],
            })

    print(f"\n[保存] {OUT_CSV}")

    # 肽长度分布
    pos_lens = [r["peptide_len"] for r in unique_rows if r["label"] == 1]
    neg_lens = [r["peptide_len"] for r in unique_rows if r["label"] == 0]
    if pos_lens:
        print(f"\n[正样本肽长] min={min(pos_lens)} max={max(pos_lens)} avg={sum(pos_lens)/len(pos_lens):.1f}")
    if neg_lens:
        print(f"[负样本肽长] min={min(neg_lens)} max={max(neg_lens)} avg={sum(neg_lens)/len(neg_lens):.1f}")

    print("\n[完成] 数据集整理完毕！")


if __name__ == "__main__":
    main()
