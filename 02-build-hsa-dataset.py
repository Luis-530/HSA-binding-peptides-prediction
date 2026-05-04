#!/usr/bin/env python3
"""02-build-hsa-dataset.py — 修订版 v3，硬编码氨基酸映射。"""
import csv, warnings, re
from pathlib import Path
from Bio.PDB import PDBParser

warnings.filterwarnings("ignore")

ROOT    = Path("hsa_data")
CPX_DIR = ROOT / "extracted" / "propedia_complex" / "complex"
DATASET = ROOT / "dataset"; DATASET.mkdir(exist_ok=True)
OUT_CSV = DATASET / "hsa_binding_peptides.csv"

AA3to1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    # 常见修饰残基
    "MSE":"M","SEC":"U","PYL":"O","HSD":"H","HSE":"H","HSP":"H",
}

HSA_MOTIFS = ["RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL", "CCKHPEAKRMPCAEDYL"]
PARSER  = PDBParser(PERMISSIVE=1, QUIET=True)
NAME_RE = re.compile(r"^([0-9][a-z0-9]{3})_([A-Za-z0-9])_([A-Za-z0-9])\.pdb$", re.I)

def chain_to_seq(chain):
    """硬编码映射，按 ATOM 顺序遍历残基，仅保留标准 HETflag=' ' 残基。"""
    seq = ""
    for res in chain:
        # 跳过水分子和配体: 标准残基的 hetero flag 是空格
        hetflag, _, _ = res.get_id()
        if hetflag.strip() and hetflag != "H_MSE":
            continue
        seq += AA3to1.get(res.get_resname().strip().upper(), "")
    return seq

def is_hsa(seq): return len(seq) >= 300 and any(m in seq for m in HSA_MOTIFS)

def process(pdb_path):
    m = NAME_RE.match(pdb_path.name)
    if not m: return None
    pdb_id, pep_cid, rec_cid = m.group(1).lower(), m.group(2), m.group(3)
    try:
        st = PARSER.get_structure(pdb_id, str(pdb_path))
    except Exception:
        return None
    model = next(st.get_models())
    chains = {c.id: c for c in model.get_chains()}
    if rec_cid not in chains or pep_cid not in chains:
        return None
    rec_seq = chain_to_seq(chains[rec_cid])
    pep_seq = chain_to_seq(chains[pep_cid])
    if not is_hsa(rec_seq):           return None
    if not (2 <= len(pep_seq) <= 50): return None
    return {"pdb_id": pdb_id, "receptor_chain": rec_cid, "peptide_chain": pep_cid,
            "peptide_len": len(pep_seq), "peptide_seq": pep_seq,
            "receptor_seq": rec_seq, "source_file": pdb_path.name}

def main():
    files = sorted(CPX_DIR.glob("*.pdb"))
    print(f"[i] Propedia complex 文件总数: {len(files)}")
    rows = []
    for i, p in enumerate(files, 1):
        if i % 5000 == 0:
            print(f"    扫描 {i}/{len(files)}，命中 HSA: {len(rows)}")
        r = process(p)
        if r: rows.append(r)

    seen, unique = set(), []
    for r in rows:
        k = (r["receptor_seq"], r["peptide_seq"])
        if k not in seen: seen.add(k); unique.append(r)

    fields = ["pdb_id","receptor_chain","peptide_chain","peptide_len",
              "peptide_seq","receptor_seq","source_file"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(unique)

    print(f"\n[✓] 去重后: {len(unique)} 条 → {OUT_CSV}")
    print(f"    原始命中: {len(rows)} 条")
    if unique:
        lens = [r["peptide_len"] for r in unique]
        print(f"    肽长度: min={min(lens)} max={max(lens)} avg={sum(lens)/len(lens):.1f}")
        print(f"    PDB IDs: {sorted({r['pdb_id'] for r in unique})}")
        print(f"    示例肽序列: {[r['peptide_seq'] for r in unique[:5]]}")

if __name__ == "__main__":
    main()