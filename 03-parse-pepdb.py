#!/usr/bin/env python3
"""03-parse-pepbdb.py — 把 PepBDB 解析成 PepMLM 训练集。

QC 规则:
- 肽长度 2 ≤ L ≤ 50 (PepMLM 论文设置)
- 受体长度 50 ≤ L ≤ 1000 (太短不是蛋白, 太长截断会丢失信息)
- 标准 20 氨基酸覆盖率 ≥ 90% (剔除非天然合成肽)
- 去重: (receptor_seq, peptide_seq) 组合唯一
"""
import csv, warnings
from pathlib import Path
from Bio.PDB import PDBParser

warnings.filterwarnings("ignore")

ROOT    = Path("hsa_data/extracted/pepbdb/pepbdb")
DATASET = Path("hsa_data/dataset"); DATASET.mkdir(exist_ok=True)
OUT_CSV = DATASET / "pepbdb_clean.csv"

AA3to1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEC":"U","HSD":"H","HSE":"H","HSP":"H","CSO":"C","CSD":"C",
    "PCA":"E","KCX":"K","LLP":"K","TPO":"T","SEP":"S","PTR":"Y",
}
PARSER = PDBParser(PERMISSIVE=1, QUIET=True)

def pdb_to_seq(pdb_path: Path):
    """读取 PDB 第一个 model, 拼接所有链上的标准氨基酸序列。返回 (序列, 标准残基占比)。"""
    try:
        st = PARSER.get_structure("x", str(pdb_path))
    except Exception:
        return "", 0.0
    seq, total, std = "", 0, 0
    for model in st:
        for chain in model:
            for res in chain:
                hetflag = res.get_id()[0]
                # 跳过水
                if hetflag == "W":
                    continue
                # 标准氨基酸 (hetflag 为空格) 或常见修饰残基
                resname = res.get_resname().strip().upper()
                if hetflag.strip() and resname not in AA3to1:
                    continue
                total += 1
                if resname in AA3to1:
                    seq += AA3to1[resname]
                    std += 1
        break  # 只取第一个 model
    cov = std / total if total else 0.0
    return seq, cov

def process_pair(folder: Path):
    pep_file = folder / "peptide.pdb"
    rec_file = folder / "receptor.pdb"
    if not (pep_file.exists() and rec_file.exists()):
        return None

    pep_seq, pep_cov = pdb_to_seq(pep_file)
    if not (2 <= len(pep_seq) <= 50) or pep_cov < 0.90:
        return None

    rec_seq, rec_cov = pdb_to_seq(rec_file)
    if not (50 <= len(rec_seq) <= 1000) or rec_cov < 0.90:
        return None

    # 文件夹名形如 "1a07_C", 拆出 PDB ID 和肽链 ID
    parts = folder.name.split("_")
    pdb_id  = parts[0].lower()
    pep_cid = parts[1] if len(parts) > 1 else "?"

    return {
        "pdb_id": pdb_id,
        "peptide_chain": pep_cid,
        "peptide_len": len(pep_seq),
        "receptor_len": len(rec_seq),
        "peptide_seq": pep_seq,
        "receptor_seq": rec_seq,
    }

def main():
    folders = [p for p in ROOT.iterdir() if p.is_dir()]
    print(f"[i] PepBDB 文件夹数: {len(folders)}")

    rows = []
    for i, f in enumerate(folders, 1):
        if i % 1000 == 0:
            print(f"    处理 {i}/{len(folders)}, 已收集 {len(rows)} 条")
        r = process_pair(f)
        if r: rows.append(r)

    # 去重
    seen, unique = set(), []
    for r in rows:
        k = (r["receptor_seq"], r["peptide_seq"])
        if k not in seen:
            seen.add(k); unique.append(r)

    fields = ["pdb_id","peptide_chain","peptide_len","receptor_len",
              "peptide_seq","receptor_seq"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(unique)

    print(f"\n[✓] 清洗后 PepBDB: {len(unique)} 条 (原始 {len(rows)})")
    print(f"    输出: {OUT_CSV}")
    if unique:
        plens = [r["peptide_len"]   for r in unique]
        rlens = [r["receptor_len"]  for r in unique]
        print(f"    肽长度:   min={min(plens)} max={max(plens)} avg={sum(plens)/len(plens):.1f}")
        print(f"    受体长度: min={min(rlens)} max={max(rlens)} avg={sum(rlens)/len(rlens):.1f}")

if __name__ == "__main__":
    main()