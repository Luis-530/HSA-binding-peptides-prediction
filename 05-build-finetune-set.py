#!/usr/bin/env python3
"""05-build-finetune-set.py — 从 train.csv 中抽取血清白蛋白家族样本, 构建 HSA 微调集。

策略:
1. 用多个保守模体匹配血清白蛋白家族 (HSA/BSA/RSA/PSA 等)
2. 按序列相似度给命中的受体打族内标签 (HSA / 其他白蛋白)
3. 输出 finetune_train.csv + finetune_val.csv, 保持 train/val 划分一致
"""
import csv
from pathlib import Path

DATASET = Path("hsa_data/dataset")
SPLITS = {
    "train": DATASET / "train.csv",
    "val":   DATASET / "val.csv",
    "test":  DATASET / "test.csv",
}
OUT_DIR = DATASET / "finetune"; OUT_DIR.mkdir(exist_ok=True)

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

# HSA 特异性模体 (近精确匹配只在 HSA 出现)
HSA_STRICT_MOTIFS = [
    "RHPYFYAPELLFFAK",     # Sudlow I 周围
    "LVRYTKKVPQVSTPTL",    # Sudlow II 周围
]

# 血清白蛋白家族共享模体 (HSA/BSA/RSA 等)
ALBUMIN_FAMILY_MOTIFS = [
    "CCKHPEAK",            # HSA/BSA 共享
    "CCHGDLLEC",           # HSA/BSA 共享
    "KECCEKPLLE",          # HSA/BSA 保守段
    "YEYARRHPD",           # Sudlow II 入口
    "LKECCEK",             # 多物种保守
    "HKDDNPNLPRL",         # 多物种保守
]

def classify(seq: str):
    """返回 ('HSA' | 'ALBUMIN_FAMILY' | None)"""
    if len(seq) < 400:  # 白蛋白家族都 ~580 aa, 太短直接跳过
        return None
    if any(m in seq for m in HSA_STRICT_MOTIFS):
        return "HSA"
    if any(m in seq for m in ALBUMIN_FAMILY_MOTIFS):
        return "ALBUMIN_FAMILY"
    return None

def process_split(split_name: str, path: Path):
    if not path.exists():
        print(f"[!] 跳过 {split_name}: 文件不存在")
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    kept = []
    counts = {"HSA": 0, "ALBUMIN_FAMILY": 0}
    for r in rows:
        label = classify(r["receptor_seq"])
        if label is None:
            continue
        r = dict(r)  # 拷贝
        r["family_label"] = label
        kept.append(r)
        counts[label] += 1

    print(f"[{split_name}] 扫描 {len(rows)} 条, 命中白蛋白家族 {len(kept)} 条 "
          f"(HSA 严格: {counts['HSA']}, 家族扩展: {counts['ALBUMIN_FAMILY']})")
    return kept

def write_csv(path: Path, rows):
    if not rows:
        print(f"[!] {path.name}: 0 条, 跳过写入")
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[✓] {path.name}: {len(rows)} 条")

def main():
    all_kept = {}
    for split, path in SPLITS.items():
        all_kept[split] = process_split(split, path)

    print("\n========== 微调集输出 ==========")
    write_csv(OUT_DIR / "finetune_train.csv", all_kept["train"])
    write_csv(OUT_DIR / "finetune_val.csv",   all_kept["val"])
    write_csv(OUT_DIR / "finetune_test.csv",  all_kept["test"])

    total = sum(len(v) for v in all_kept.values())
    print(f"\n总计: {total} 条白蛋白家族 肽-受体 对")

    # 统计肽长度分布
    all_rows = [r for v in all_kept.values() for r in v]
    if all_rows:
        plens = [int(r["peptide_len"]) for r in all_rows]
        print(f"肽长度: min={min(plens)} max={max(plens)} "
              f"avg={sum(plens)/len(plens):.1f}")
        hsa_rows = [r for r in all_rows if r["family_label"] == "HSA"]
        if hsa_rows:
            print(f"\nHSA 严格命中样例 PDB:")
            for r in hsa_rows[:5]:
                print(f"  {r['pdb_id']}_{r['peptide_chain']}  "
                      f"肽长={r['peptide_len']}  seq={r['peptide_seq'][:30]}")

if __name__ == "__main__":
    main()