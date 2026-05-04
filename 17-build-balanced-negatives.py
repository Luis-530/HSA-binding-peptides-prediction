#!/usr/bin/env python3
"""17-build-balanced-negatives.py — 构建长度平衡的负样本数据集。

动机:
  脚本 16 使用纳米抗体(~120aa)作为负样本、肽(~21aa)作为正样本,
  模型仅靠序列长度即可完美分类 (AUROC=1.0), 未学到 HSA 结合特异性。

策略:
  1. 保留 23 条实验验证的非 HSA 结合肽 (最高质量负样本)
  2. 从 PepBDB 中筛选非白蛋白受体的肽, 按正样本长度分布采样
  3. 这些 PepBDB 肽天然结合其他蛋白 → "硬负样本" (与 HSA 配对)
  4. 确保正负样本长度分布一致, 消除长度捷径

输入:
  - hsa_data/dataset/hsa_binding_peptides.csv     (171 正样本)
  - additional_hsa_data/data-negative.csv          (23 真实负样本)
  - hsa_data/dataset/pepbdb_clean.csv              (9604 PepBDB 对)

输出:
  - hsa_data/dataset/hsa_balanced_train.csv        (~342 条: 171正 + ~171负)
"""
import csv, json, random, re
from pathlib import Path
from collections import Counter

import numpy as np

# ========== 配置 ==========
BASE       = Path(".")
POS_FILE   = BASE / "hsa_data/dataset/hsa_binding_peptides.csv"
NEG_FILE   = BASE / "additional_hsa_data/data-negative.csv"
PEPBDB     = BASE / "hsa_data/dataset/pepbdb_clean.csv"
PAPER_JSON = BASE / "additional_hsa_data/paper.json"
OUT_FILE   = BASE / "hsa_data/dataset/hsa_balanced_train.csv"

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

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

# 白蛋白排除 motifs (与 11-finetune-esm2.py 一致)
ALBUMIN_MOTIFS = ["RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL", "CCKHPEAK"]

# QC 阈值
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_PEP_LEN, MAX_PEP_LEN = 2, 50
MIN_STD_RATIO = 0.90


# ========== 工具函数 ==========

def std_aa_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in STANDARD_AA) / len(seq)


def clean_seq(seq: str) -> str:
    return re.sub(r"\s+", "", seq).upper()


def passes_qc(seq: str) -> bool:
    n = len(seq)
    return MIN_PEP_LEN <= n <= MAX_PEP_LEN and std_aa_ratio(seq) >= MIN_STD_RATIO


def is_albumin_receptor(receptor_seq: str) -> bool:
    return any(m in receptor_seq for m in ALBUMIN_MOTIFS)


# ========== 数据加载 ==========

def load_positives():
    """加载 171 条 HSA 结合正样本。"""
    rows = []
    with open(POS_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seq = r["peptide_seq"]
            rows.append({
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r.get("peptide_chain", "A"),
                "peptide_seq":   seq,
                "peptide_len":   len(seq),
                "receptor_seq":  r["receptor_seq"],
                "source":        r.get("source", "unknown"),
                "label":         1,
                "neg_source":    "",
            })
    return rows


def load_real_negatives():
    """加载手动标注的非 HSA 结合肽。"""
    paper_map = {}
    if PAPER_JSON.exists():
        with open(PAPER_JSON, encoding="utf-8") as f:
            paper_map = json.load(f)

    rows = []
    with open(NEG_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seq = clean_seq(r["peptide_seq"])
            if not passes_qc(seq):
                continue
            pid = r.get("paper_id", "")
            rows.append({
                "pdb_id":        r["peptide_chain"],
                "peptide_chain": "A",
                "peptide_seq":   seq,
                "peptide_len":   len(seq),
                "receptor_seq":  HSA_SEQ,
                "source":        f"literature_paper{pid}_negative",
                "label":         0,
                "neg_source":    "literature_negative",
            })
    return rows


def load_pepbdb_candidates():
    """加载 PepBDB 非白蛋白候选肽。"""
    candidates = []
    seen = set()
    with open(PEPBDB, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            receptor = r["receptor_seq"]
            if is_albumin_receptor(receptor):
                continue
            pep = r["peptide_seq"]
            if not pep or pep in seen:
                continue
            if not passes_qc(pep):
                continue
            seen.add(pep)
            candidates.append({
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r.get("peptide_chain", "A"),
                "peptide_seq":   pep,
                "peptide_len":   len(pep),
                "original_receptor": receptor[:20] + "...",  # 仅记录摘要
            })
    return candidates


# ========== 长度匹配采样 ==========

def length_matched_sample(candidates, pos_length_hist, n_target, exclude_seqs):
    """按正样本长度分布从候选中采样。"""
    total_pos = sum(pos_length_hist.values())

    # 按长度分组候选
    by_length = {}
    for c in candidates:
        if c["peptide_seq"] in exclude_seqs:
            continue
        l = c["peptide_len"]
        by_length.setdefault(l, []).append(c)

    selected = []
    deficit = 0

    # 按比例分配采样数
    for length, count in sorted(pos_length_hist.items()):
        n_needed = round(count / total_pos * n_target)
        available = by_length.get(length, [])

        if len(available) >= n_needed:
            sampled = random.sample(available, n_needed)
        else:
            sampled = list(available)
            # 尝试邻近长度补充
            for delta in [1, -1, 2, -2]:
                if len(sampled) >= n_needed:
                    break
                adj = by_length.get(length + delta, [])
                adj_unused = [c for c in adj if c not in sampled and c["peptide_seq"] not in exclude_seqs]
                still_need = n_needed - len(sampled)
                sampled.extend(adj_unused[:still_need])
            deficit += max(0, n_needed - len(sampled))

        selected.extend(sampled)
        # 从候选中移除已选的
        for s in sampled:
            seq = s["peptide_seq"]
            exclude_seqs.add(seq)

    # 如果总量不足，从剩余候选随机补充
    if len(selected) < n_target:
        remaining = []
        for cands in by_length.values():
            remaining.extend([c for c in cands if c["peptide_seq"] not in exclude_seqs])
        random.shuffle(remaining)
        still_need = n_target - len(selected)
        selected.extend(remaining[:still_need])

    return selected


# ========== 主流程 ==========

def main():
    print("=" * 60)
    print("构建长度平衡的负样本数据集")
    print("=" * 60)

    # 1. 加载正样本
    positives = load_positives()
    pos_seqs = {r["peptide_seq"] for r in positives}
    pos_lengths = [r["peptide_len"] for r in positives]
    print(f"\n[正样本] {len(positives)} 条")
    print(f"  长度: min={min(pos_lengths)}, max={max(pos_lengths)}, "
          f"mean={np.mean(pos_lengths):.1f}, median={np.median(pos_lengths):.0f}")

    # 2. 加载真实负样本
    real_negs = load_real_negatives()
    # 去重: 排除与正样本相同的序列
    real_negs = [r for r in real_negs if r["peptide_seq"] not in pos_seqs]
    real_neg_seqs = {r["peptide_seq"] for r in real_negs}
    print(f"\n[真实负样本] {len(real_negs)} 条 (QC + 去重后)")

    # 3. 加载 PepBDB 候选
    pepbdb_cands = load_pepbdb_candidates()
    print(f"\n[PepBDB 候选] {len(pepbdb_cands)} 条 (非白蛋白, QC 通过)")

    # 4. 长度匹配采样
    n_pos = len(positives)
    n_real_neg = len(real_negs)
    n_pepbdb_needed = n_pos - n_real_neg  # 目标 1:1 比例

    print(f"\n[采样] 目标 {n_pos} 负样本 = {n_real_neg} 真实 + {n_pepbdb_needed} PepBDB")

    pos_length_hist = Counter(pos_lengths)
    exclude = pos_seqs | real_neg_seqs

    pepbdb_sampled = length_matched_sample(pepbdb_cands, pos_length_hist, n_pepbdb_needed, exclude)
    print(f"[采样] 实际获取 PepBDB 负样本: {len(pepbdb_sampled)} 条")

    # 转换 PepBDB 采样为标准格式
    pepbdb_negs = []
    for c in pepbdb_sampled:
        pepbdb_negs.append({
            "pdb_id":        c["pdb_id"],
            "peptide_chain": c["peptide_chain"],
            "peptide_seq":   c["peptide_seq"],
            "peptide_len":   c["peptide_len"],
            "receptor_seq":  HSA_SEQ,  # 与 HSA 配对
            "source":        "pepbdb_non_albumin",
            "label":         0,
            "neg_source":    "pepbdb_non_albumin",
        })

    # 5. 合并
    all_negatives = real_negs + pepbdb_negs
    combined = positives + all_negatives

    print(f"\n{'='*60}")
    print(f"[数据集汇总]")
    print(f"  正样本:          {n_pos} 条")
    print(f"  负样本 (总计):   {len(all_negatives)} 条")
    print(f"    - 真实负样本:    {len(real_negs)} 条 (实验验证)")
    print(f"    - PepBDB 硬负样本: {len(pepbdb_negs)} 条 (非 HSA 结合肽)")
    print(f"  总计:            {len(combined)} 条")

    # 6. 长度分布对比
    neg_lengths = [r["peptide_len"] for r in all_negatives]
    print(f"\n[长度分布对比]")
    print(f"  正样本: min={min(pos_lengths)}, max={max(pos_lengths)}, "
          f"mean={np.mean(pos_lengths):.1f} ± {np.std(pos_lengths):.1f}")
    print(f"  负样本: min={min(neg_lengths)}, max={max(neg_lengths)}, "
          f"mean={np.mean(neg_lengths):.1f} ± {np.std(neg_lengths):.1f}")

    # KS 检验
    from scipy.stats import ks_2samp
    ks_stat, ks_p = ks_2samp(pos_lengths, neg_lengths)
    print(f"  KS 检验: statistic={ks_stat:.4f}, p-value={ks_p:.4f}")
    if ks_p > 0.05:
        print(f"  ✓ 长度分布无显著差异 (p > 0.05)")
    else:
        print(f"  ⚠ 长度分布存在显著差异 (p < 0.05)")

    # 长度直方图 (文本)
    print(f"\n[长度分布直方图]")
    bins = range(0, MAX_PEP_LEN + 5, 5)
    pos_hist = np.histogram(pos_lengths, bins=bins)[0]
    neg_hist = np.histogram(neg_lengths, bins=bins)[0]
    print(f"  {'Range':>10s}  {'Pos':>5s}  {'Neg':>5s}")
    for i in range(len(bins) - 1):
        if pos_hist[i] > 0 or neg_hist[i] > 0:
            print(f"  {bins[i]:>3d}-{bins[i+1]:>3d} aa  {pos_hist[i]:>5d}  {neg_hist[i]:>5d}")

    # 7. 保存
    fields = ["pdb_id", "peptide_chain", "peptide_len", "receptor_len",
              "peptide_seq", "receptor_seq", "source", "label", "neg_source"]
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in combined:
            w.writerow({
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r.get("peptide_chain", "A"),
                "peptide_len":   r["peptide_len"],
                "receptor_len":  HSA_LEN,
                "peptide_seq":   r["peptide_seq"],
                "receptor_seq":  r["receptor_seq"],
                "source":        r["source"],
                "label":         r["label"],
                "neg_source":    r.get("neg_source", ""),
            })

    print(f"\n[保存] {OUT_FILE}")
    print("\n[完成] 下一步: 运行 18-train-balanced.py 进行训练")


if __name__ == "__main__":
    main()
