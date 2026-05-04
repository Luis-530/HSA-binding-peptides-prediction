#!/usr/bin/env python3
"""04-cluster-split.py — 用 MMseqs2 对受体序列聚类, 避免数据泄漏地划分 train/val/test。

策略:
1. 把 pepbdb_clean.csv 的 receptor_seq 写成 FASTA
2. 调 mmseqs easy-cluster, 30% identity, 80% 覆盖
3. 同一簇的所有样本进同一个 split
4. 按 8:1:1 分配 train/val/test
"""
import csv, subprocess, random, shutil
from pathlib import Path
from collections import defaultdict

random.seed(42)

DATASET = Path("hsa_data/dataset")
INPUT   = DATASET / "pepbdb_clean.csv"
WORKDIR = DATASET / "mmseqs_work"; WORKDIR.mkdir(exist_ok=True)
FASTA   = WORKDIR / "receptors.fasta"
PREFIX  = WORKDIR / "cluster"
TMP     = WORKDIR / "tmp"

OUT_TRAIN = DATASET / "train.csv"
OUT_VAL   = DATASET / "val.csv"
OUT_TEST  = DATASET / "test.csv"

IDENTITY = 0.3   # 30% 序列一致性 (PepMLM 论文标准)
COVERAGE = 0.8

# ---------- Step 1: CSV → FASTA ----------
def write_fasta():
    with open(INPUT, encoding="utf-8") as f, open(FASTA, "w") as fa:
        reader = csv.DictReader(f)
        rows = list(reader)
    # 用行号作 ID, 后面回查方便
    seen = {}
    for i, r in enumerate(rows):
        seq = r["receptor_seq"]
        # 去重: 同一受体序列只输出一次, 但记录所有行号映射
        if seq not in seen:
            seen[seq] = f"rec{i:06d}"
    with open(FASTA, "w") as fa:
        for seq, rid in seen.items():
            fa.write(f">{rid}\n{seq}\n")
    print(f"[i] 写入 {len(seen)} 条唯一受体到 FASTA (原始 {len(rows)} 行)")
    return rows, seen   # rows 是原始 CSV 数据, seen 是 seq→id 的映射

# ---------- Step 2: 调用 MMseqs2 ----------
def find_mmseqs():
    """Windows 上 conda 装的 mmseqs 实际是 mmseqs.bat, 需要显式查找。"""
    for name in ("mmseqs", "mmseqs.bat", "mmseqs.exe"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError(
        "找不到 mmseqs。请确认已 `conda install -c bioconda mmseqs2`，"
        "并在当前激活的 conda 环境下运行此脚本。"
    )

def run_mmseqs():
    mmseqs_exe = find_mmseqs()
    print(f"[i] 使用 mmseqs: {mmseqs_exe}")
    
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)

    db_path = f"{PREFIX}_db"
    clu_path = f"{PREFIX}_clu"
    tsv_path = f"{PREFIX}_cluster.tsv"

    # 1. 构建序列数据库 (createdb)
    cmd1 = [mmseqs_exe, "createdb", str(FASTA), db_path]
    
    # 2. 核心聚类 (cluster)
    cmd2 = [
        mmseqs_exe, "cluster", db_path, clu_path, str(TMP),
        "--min-seq-id", str(IDENTITY), "-c", str(COVERAGE), "--cov-mode", "0"
    ]
    
    # 3. 导出聚类结果 TSV (createtsv)，这正是 parse_clusters 真正需要的文件
    cmd3 = [mmseqs_exe, "createtsv", db_path, db_path, clu_path, tsv_path]

    for i, cmd in enumerate([cmd1, cmd2, cmd3], 1):
        print(f"[i] 执行步骤 {i}/3: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, shell=True)

# ---------- Step 3: 解析聚类结果 ----------
def parse_clusters():
    """读 cluster_cluster.tsv: 每行 <cluster_rep>\t<member>。返回 {member_id: cluster_rep}。"""
    tsv = Path(f"{PREFIX}_cluster.tsv")
    member_to_rep = {}
    with open(tsv) as f:
        for line in f:
            rep, mem = line.strip().split("\t")
            member_to_rep[mem] = rep
    n_clusters = len(set(member_to_rep.values()))
    print(f"[i] 共 {n_clusters} 个簇 (从 {len(member_to_rep)} 条受体序列)")
    return member_to_rep

# ---------- Step 4: 按簇划分 ----------
def split_by_cluster(rows, seq2id, member_to_rep):
    """同一 cluster_rep 的所有样本只能进一个 split。"""
    # 收集每个簇下的所有原始 CSV 行
    cluster_to_rows = defaultdict(list)
    for r in rows:
        rid = seq2id[r["receptor_seq"]]
        rep = member_to_rep.get(rid, rid)
        cluster_to_rows[rep].append(r)

    cluster_ids = list(cluster_to_rows.keys())
    random.shuffle(cluster_ids)

    n = len(cluster_ids)
    n_train = int(n * 0.8)
    n_val   = int(n * 0.1)
    train_clusters = set(cluster_ids[:n_train])
    val_clusters   = set(cluster_ids[n_train:n_train+n_val])
    test_clusters  = set(cluster_ids[n_train+n_val:])

    train, val, test = [], [], []
    for cid, rs in cluster_to_rows.items():
        if cid in train_clusters: train.extend(rs)
        elif cid in val_clusters: val.extend(rs)
        else: test.extend(rs)

    return train, val, test

def write_csv(path, rows):
    if not rows: return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def main():
    rows, seq2id = write_fasta()
    run_mmseqs()
    member_to_rep = parse_clusters()
    train, val, test = split_by_cluster(rows, seq2id, member_to_rep)

    write_csv(OUT_TRAIN, train)
    write_csv(OUT_VAL,   val)
    write_csv(OUT_TEST,  test)

    total = len(train)+len(val)+len(test)
    print(f"\n[✓] 数据集划分完成 (按 30% identity 聚类, 防泄漏):")
    print(f"    train: {len(train):>5}  ({len(train)/total*100:.1f}%)")
    print(f"    val:   {len(val):>5}  ({len(val)/total*100:.1f}%)")
    print(f"    test:  {len(test):>5}  ({len(test)/total*100:.1f}%)")
    print(f"    输出目录: {DATASET.resolve()}")

if __name__ == "__main__":
    main()