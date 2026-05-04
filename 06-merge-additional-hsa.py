#!/usr/bin/env python3
"""06-merge-additional-hsa.py — 整合手动收集的 HSA 结合肽数据, 写入 hsa_binding_peptides.csv。

数据来源:
  1. additional_hsa_data/data.csv              — 文献手工整理
  2. additional_hsa_data/WO2009127691A1_*.csv   — 专利 WO2009127691A1
  3. additional_hsa_data/WO2011095545A1_*.csv   — 专利 WO2011095545A1

QC 过滤:
  - 仅纳入 recommended_for_finetuning_as_full_sequence=True 的专利条目
  - 肽长度 2–50 aa
  - 标准氨基酸覆盖率 ≥ 90%
  - 按肽序列去重 (受体恒为 HSA)
"""
import csv, json, re
from pathlib import Path

ADD_DIR = Path("additional_hsa_data")
DATASET = Path("hsa_data/dataset"); DATASET.mkdir(parents=True, exist_ok=True)
OUT_CSV = DATASET / "hsa_binding_peptides.csv"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# 人血清白蛋白 (HSA) 成熟序列, UniProt P02768 (25-609)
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

MIN_PEP_LEN = 2
MAX_PEP_LEN = 50
MIN_STD_RATIO = 0.90


def std_aa_ratio(seq: str) -> float:
    """标准氨基酸占比。"""
    if not seq:
        return 0.0
    return sum(1 for c in seq if c in STANDARD_AA) / len(seq)


def clean_seq(seq: str) -> str:
    """去除空白、统一大写。"""
    return re.sub(r"\s+", "", seq).upper()


def passes_qc(seq: str) -> bool:
    """QC: 长度 + 标准氨基酸覆盖率。"""
    n = len(seq)
    if n < MIN_PEP_LEN or n > MAX_PEP_LEN:
        return False
    if std_aa_ratio(seq) < MIN_STD_RATIO:
        return False
    return True


# ---------- 读取各数据源 ----------

def load_data_csv() -> list[dict]:
    """读取文献手工数据。"""
    path = ADD_DIR / "data.csv"
    if not path.exists():
        print(f"[!] 未找到 {path}")
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 读取来源映射
    paper_map = {}
    pj = ADD_DIR / "paper.json"
    if pj.exists():
        with open(pj, encoding="utf-8") as f:
            paper_map = json.load(f)

    results = []
    for r in rows:
        seq = clean_seq(r["peptide_seq"])
        pid = r.get("paper_id", "")
        source_url = paper_map.get(pid, "")
        results.append({
            "peptide_id":  r.get("peptide_chain", ""),
            "peptide_seq": seq,
            "peptide_len": len(seq),
            "source":      f"literature_paper{pid}",
            "source_url":  source_url,
        })
    return results


def load_patent_csv(filename: str, patent_id: str) -> list[dict]:
    """读取专利数据, 仅保留 recommended_for_finetuning_as_full_sequence=True。"""
    path = ADD_DIR / filename
    if not path.exists():
        print(f"[!] 未找到 {path}")
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for r in rows:
        if r.get("recommended_for_finetuning_as_full_sequence", "").strip().lower() != "true":
            continue
        seq = clean_seq(r["sequence"])
        clone = r.get("clone_id", "").strip()
        results.append({
            "peptide_id":  clone or f"SEQ{r.get('seq_id_no', '')}",
            "peptide_seq": seq,
            "peptide_len": len(seq),
            "source":      f"patent_{patent_id}",
            "source_url":  f"https://patents.google.com/patent/{patent_id}",
        })
    return results


# ---------- 主流程 ----------

def main():
    # 1. 汇总所有来源
    all_raw = []
    src_counts = {}

    lit = load_data_csv()
    all_raw.extend(lit)
    src_counts["文献手工 (data.csv)"] = len(lit)

    p1 = load_patent_csv("WO2009127691A1_HSA_peptides_dataset.csv", "WO2009127691A1")
    all_raw.extend(p1)
    src_counts["专利 WO2009127691A1"] = len(p1)

    p2 = load_patent_csv("WO2011095545A1_HSA_peptides_dataset.csv", "WO2011095545A1")
    all_raw.extend(p2)
    src_counts["专利 WO2011095545A1"] = len(p2)

    print("=" * 50)
    print("数据来源统计 (过滤前):")
    for name, cnt in src_counts.items():
        print(f"  {name}: {cnt} 条")
    print(f"  合计: {len(all_raw)} 条")

    # 2. QC 过滤
    passed = []
    rejected = {"长度过短": 0, "长度过长": 0, "非标AA过多": 0}
    for r in all_raw:
        seq = r["peptide_seq"]
        n = len(seq)
        if n < MIN_PEP_LEN:
            rejected["长度过短"] += 1
        elif n > MAX_PEP_LEN:
            rejected["长度过长"] += 1
        elif std_aa_ratio(seq) < MIN_STD_RATIO:
            rejected["非标AA过多"] += 1
        else:
            passed.append(r)

    print(f"\nQC 过滤 (肽长 {MIN_PEP_LEN}-{MAX_PEP_LEN} aa, 标准AA ≥ {MIN_STD_RATIO:.0%}):")
    for reason, cnt in rejected.items():
        if cnt > 0:
            print(f"  淘汰 — {reason}: {cnt} 条")
    print(f"  通过: {passed.__len__()} 条")

    # 3. 按 peptide_seq 去重 (受体恒为 HSA, 相同肽序列视为同一对)
    seen = set()
    unique = []
    dup_count = 0
    for r in passed:
        if r["peptide_seq"] in seen:
            dup_count += 1
            continue
        seen.add(r["peptide_seq"])
        unique.append(r)

    print(f"\n去重: 移除 {dup_count} 条重复肽序列")
    print(f"最终: {len(unique)} 条唯一 HSA 结合肽")

    # 4. 写入 CSV — 格式兼容 pepbdb_clean.csv 下游管线
    fields = [
        "pdb_id", "peptide_chain", "peptide_len", "receptor_len",
        "peptide_seq", "receptor_seq", "source", "source_url",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in unique:
            w.writerow({
                "pdb_id":         r["peptide_id"],
                "peptide_chain":  "A",                # 无晶体链信息, 统一标 A
                "peptide_len":    r["peptide_len"],
                "receptor_len":   HSA_LEN,
                "peptide_seq":    r["peptide_seq"],
                "receptor_seq":   HSA_SEQ,
                "source":         r["source"],
                "source_url":     r["source_url"],
            })

    print(f"\n[OK] 输出: {OUT_CSV}")
    print(f"    共 {len(unique)} 条  |  受体长度: {HSA_LEN} aa")

    # 5. 简要统计
    if unique:
        lens = [r["peptide_len"] for r in unique]
        print(f"\n肽长度分布:")
        print(f"  min={min(lens)}  max={max(lens)}  avg={sum(lens)/len(lens):.1f}")
        # 来源分布
        from collections import Counter
        src_dist = Counter(r["source"] for r in unique)
        print(f"\n来源分布:")
        for src, cnt in src_dist.most_common():
            print(f"  {src}: {cnt} 条")


if __name__ == "__main__":
    main()
