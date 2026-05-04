#!/usr/bin/env python3
"""10-baseline-eval-v2.py — ESM-2 基线评估（支持 Domain-Adapted Encoder）。

改进点 (vs v1):
  1. 支持加载 Domain-Adapted checkpoint (models/esm2_650m_domain_adapted/best_da.pt)
  2. 支持使用 hsa_balanced_train.csv 中的真实负样本（含 literature_negative）
  3. 对比原始 ESM-2 vs DA encoder 的表现
  4. 支持两种嵌入模式: CLS-only vs CLS+mean_pooling

运行:
  python 10-baseline-eval-v2.py              # 使用原始 ESM-2
  python 10-baseline-eval-v2.py --use-da     # 使用 DA encoder
"""
import argparse, csv, json, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold, KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from typing import List, Dict, Tuple, Set

# ========== 路径配置 ==========
BASE       = Path(".")
DATA_DIR   = BASE / "hsa_data" / "dataset"
MODEL_DIR  = BASE / "models" / "esm2_650m"
DA_CKPT_DIR = BASE / "models" / "esm2_650m_domain_adapted"
OUT_DIR    = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

# ========== 随机种子 ==========
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ========== ESM-2 配置 ==========
SEQ_MAX_LEN      = 1024
BATCH_SIZE_EMBED = 8
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")

# ========== 交叉验证配置 ==========
N_FOLDS = 5

# 白蛋白排除 motifs
ALBUMIN_MOTIFS = ["RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL", "CCKHPEAK"]


# ========== 1. 数据加载 ==========

def load_hsa_binding() -> List[dict]:
    """加载 HSA 结合正样本。"""
    rows = []
    with open(DATA_DIR / "hsa_binding_peptides.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "receptor_seq": r["receptor_seq"],
                "peptide_seq":  r["peptide_seq"],
                "pdb_id":       r["pdb_id"],
                "source":       r.get("source", "unknown"),
            })
    return rows


def load_balanced_data() -> Tuple[List[dict], List[dict]]:
    """加载平衡数据集（正样本 + 真实负样本）。"""
    bal_file = DATA_DIR / "hsa_balanced_train.csv"
    if not bal_file.exists():
        print(f"[!] {bal_file} 不存在，将使用生成的负样本")
        return [], []

    positives, negatives = [], []
    with open(bal_file, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "receptor_seq": r["receptor_seq"],
                "peptide_seq":  r["peptide_seq"],
                "pdb_id":       r["pdb_id"],
                "source":       r.get("source", "unknown"),
                "label":        int(r["label"]),
                "neg_source":   r.get("neg_source", ""),
            }
            if row["label"] == 1:
                positives.append(row)
            else:
                negatives.append(row)

    print(f"[平衡数据] 正样本: {len(positives)}, 负样本: {len(negatives)} "
          f"(文献: {sum(1 for n in negatives if n['neg_source']=='literature_negative')}, "
          f"PepBDB: {sum(1 for n in negatives if n['neg_source']=='pepbdb_non_albumin')})")
    return positives, negatives


def load_negative_candidates() -> List[str]:
    """从 PepBDB 中加载非 HSA 受体的肽序列作为负样本候选。"""
    candidates = []
    seen_pep = set()
    try:
        with open(DATA_DIR / "pepbdb_clean.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rec = r["receptor_seq"]
                if any(m in rec for m in ALBUMIN_MOTIFS):
                    continue
                pep = r["peptide_seq"]
                if pep and pep not in seen_pep:
                    seen_pep.add(pep)
                    candidates.append(pep)
    except FileNotFoundError:
        print("[!] pepbdb_clean.csv 不存在")
    return candidates


# ========== 2. MMseqs2 肽序列聚类 ==========

def cluster_peptides_faiss_style(peptide_seqs: List[str], min_id: float = 0.40
                                  ) -> List[int]:
    """用 MMseqs2 对肽序列聚类 (min_seq_id=40%)。"""
    tmp = Path(tempfile.mkdtemp(prefix="mmseqs_pep_"))
    fasta   = tmp / "peptides.fasta"
    db      = tmp / "pep_db"
    clust   = tmp / "pep_clust"

    with open(fasta, "w", encoding="utf-8") as f:
        for i, seq in enumerate(peptide_seqs):
            f.write(f">pep_{i}\n{seq}\n")

    cmd = [
        MMSEQS_BIN, "easy-cluster",
        str(fasta), str(db), str(clust),
        "--min-seq-id", str(min_id), "-s", "5",
        "--cov-mode", "1", "--cluster-mode", "1",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception as e:
        print(f"[!] MMseqs2 聚类失败: {e}")
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(peptide_seqs)))

    tsv_candidates = [
        clust / "clust_cluster.tsv",
        clust / "cluster.tsv",
        clust / "clusterDB_cluster.tsv",
    ]
    cluster_tsv = next((p for p in tsv_candidates if p.exists()), None)

    if cluster_tsv is None:
        print(f"[!] 未找到聚类结果文件, 跳过聚类")
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(peptide_seqs)))

    label_map = {}
    with open(cluster_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rep = parts[0].replace("pep_", "")
            members = [m.replace("pep_", "") for m in parts[1:]]
            try:
                rep_idx = int(rep)
            except ValueError:
                continue
            for m in members:
                try:
                    label_map[int(m)] = rep_idx
                except ValueError:
                    pass

    for i in range(len(peptide_seqs)):
        if i not in label_map:
            label_map[i] = i

    cluster_labels = [label_map[i] for i in range(len(peptide_seqs))]
    shutil.rmtree(tmp, ignore_errors=True)
    return cluster_labels


# ========== 3. 负样本生成 ==========

def generate_negatives_for_fold(
    pos_in_fold: List[dict],
    neg_candidates: List[str],
    all_pos_seqs: Set[str],
    n_neg: int,
) -> List[dict]:
    """为单个 fold 生成 n_neg 个负样本。"""
    negs = []
    hsa_receptor = pos_in_fold[0]["receptor_seq"]

    if neg_candidates:
        pool = neg_candidates.copy()
        random.shuffle(pool)
        for pep in pool:
            if len(negs) >= n_neg:
                break
            if 2 <= len(pep) <= 50:
                negs.append({
                    "receptor_seq": hsa_receptor,
                    "peptide_seq":  pep,
                    "pdb_id":       "neg_pepbdb",
                    "source":       "random_pairing_pepbdb",
                    "neg_source":   "generated_pepbdb",
                })

    if len(negs) < n_neg:
        pos_peps = [p["peptide_seq"] for p in pos_in_fold]
        for _ in range(20):
            shuffled = pos_peps.copy()
            random.shuffle(shuffled)
            for seq in shuffled:
                if len(negs) >= n_neg:
                    break
                if seq not in all_pos_seqs:
                    negs.append({
                        "receptor_seq": hsa_receptor,
                        "peptide_seq":  seq,
                        "pdb_id":       "neg_shuffle",
                        "source":       "shuffled_peptide",
                        "neg_source":   "generated_shuffle",
                    })

    if len(negs) < n_neg:
        print(f"    [!] 仅生成 {len(negs)}/{n_neg} 条负样本")
    return negs


# ========== 4. ESM-2 嵌入提取 ==========

def load_esm2_model(use_da: bool = False):
    """加载 ESM-2 模型（原始或 Domain-Adapted）。"""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    if use_da and (DA_CKPT_DIR / "best_da.pt").exists():
        print(f"[加载] Domain-Adapted ESM-2 from {DA_CKPT_DIR / 'best_da.pt'}...")
        model = AutoModel.from_pretrained(str(MODEL_DIR))

        # 加载 DA checkpoint 的 ESM 部分
        da_state = torch.load(DA_CKPT_DIR / "best_da.pt", weights_only=True)
        esm_state = {k.replace("esm.", ""): v for k, v in da_state.items() if k.startswith("esm.")}
        model.load_state_dict(esm_state, strict=False)
        print(f"[完成] 加载 DA encoder 权重 ({len(esm_state)} 参数张量)")
    else:
        if use_da:
            print(f"[!] DA checkpoint 不存在，使用原始 ESM-2")
        print(f"[加载] 原始 ESM-2 650M from {MODEL_DIR}...")
        model = AutoModel.from_pretrained(str(MODEL_DIR))
        print(f"[完成] hidden_dim={model.config.hidden_size}")

    model = model.to(DEVICE)
    model.eval()
    return model, tokenizer


def extract_pair_embeddings(
    pairs: List[dict], model, tokenizer, desc: str = "",
    use_mean_pooling: bool = False
) -> np.ndarray:
    """批量提取配对嵌入。

    Args:
        use_mean_pooling: 如果 True，返回 CLS+mean_pooling (2560-dim)，否则仅 CLS (1280-dim)
    """
    rec_seqs = [p["receptor_seq"] for p in pairs]
    pep_seqs = [p["peptide_seq"]  for p in pairs]
    sep = tokenizer.pad_token
    combined = [f"{r}{sep}{pep}" for r, pep in zip(rec_seqs, pep_seqs)]

    n = len(combined)
    step = BATCH_SIZE_EMBED
    feats = []
    t0 = time.time()

    for i in range(0, n, step):
        batch_texts = combined[i:i+step]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=SEQ_MAX_LEN,
            add_special_tokens=True,
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]

        if use_mean_pooling:
            # CLS + mean pooling (2560-dim)
            cls_vec = last_hidden[:, 0, :]
            mask_expanded = inputs["attention_mask"].unsqueeze(-1).float()
            mean_vec = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)
            combined_vec = torch.cat([cls_vec, mean_vec], dim=-1).cpu().numpy()
            feats.append(combined_vec)
        else:
            # CLS only (1280-dim)
            cls_vec = last_hidden[:, 0, :].cpu().numpy()
            feats.append(cls_vec)

        done = min(i + step, n)
        if (i // step + 1) % 20 == 0 or done == n:
            elapsed = time.time() - t0
            speed = done / elapsed if elapsed > 0 else 0
            print(f"    {desc}: {done}/{n}  {speed:.1f} seq/s")

    embeddings = np.concatenate(feats, axis=0)
    print(f"    {desc} 完成: {embeddings.shape}  耗时 {time.time()-t0:.1f}s")
    return embeddings


# ========== 5. 训练 & 评估 ==========

def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc":      float(roc_auc_score(y_true, y_prob)),
        "aupr":       float(average_precision_score(y_true, y_prob)),
        "accuracy":   float(accuracy_score(y_true, y_pred)),
        "precision":  float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":     float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":         float(f1_score(y_true, y_pred, zero_division=0)),
    }


def plot_curves(fold_metrics: List[dict], out_prefix: str, title: str = "Baseline"):
    """绘制各 fold AUROC/AUPR 箱线图。"""
    aurocs = [m["auroc"] for m in fold_metrics]
    auprs  = [m["aupr"]  for m in fold_metrics]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(range(1, N_FOLDS+1), aurocs, color="steelblue", alpha=0.8)
    axes[0].axhline(np.mean(aurocs), color="red", linestyle="--",
                     label=f"Mean={np.mean(aurocs):.3f}")
    axes[0].set_xlabel("Fold"); axes[0].set_ylabel("AUROC")
    axes[0].set_title(f"{title} — AUROC per Fold"); axes[0].set_xticks(range(1, N_FOLDS+1))
    axes[0].legend(); axes[0].set_ylim(0.4, 1.05)
    for i, v in enumerate(aurocs, 1):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    axes[1].bar(range(1, N_FOLDS+1), auprs, color="darkorange", alpha=0.8)
    axes[1].axhline(np.mean(auprs), color="red", linestyle="--",
                     label=f"Mean={np.mean(auprs):.3f}")
    axes[1].set_xlabel("Fold"); axes[1].set_ylabel("AUPR")
    axes[1].set_title(f"{title} — AUPR per Fold"); axes[1].set_xticks(range(1, N_FOLDS+1))
    axes[1].legend(); axes[1].set_ylim(0.4, 1.05)
    for i, v in enumerate(auprs, 1):
        axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    fig.savefig(f"{out_prefix}_cv_folds.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_prefix}_cv_folds.png")


def plot_aggregate_curves(all_y_true, all_y_prob, out_prefix: str, title: str = "Baseline"):
    """绘制聚合后的 ROC 和 PR 曲线。"""
    fpr, tpr, _ = roc_curve(all_y_true, all_y_prob)
    prec, rec, _ = precision_recall_curve(all_y_true, all_y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    auroc = roc_auc_score(all_y_true, all_y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"{title} (AUROC={auroc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve (aggregated test)"); axes[0].legend(); axes[0].grid(alpha=0.3)

    aupr = average_precision_score(all_y_true, all_y_prob)
    baseline = np.mean(all_y_true)
    axes[1].plot(rec, prec, lw=2, label=f"{title} (AUPR={aupr:.3f})")
    axes[1].axhline(baseline, linestyle="--", color="gray", lw=1,
                    label=f"Random (P={baseline:.3f})")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve (aggregated test)"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.savefig(f"{out_prefix}_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_prefix}_curves.png")


def plot_comparison_bar(models_results: dict, out_path: str):
    """绘制多模型对比柱状图。"""
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    x = np.arange(len(keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 5))

    colors = ["steelblue", "forestgreen", "crimson"]
    for i, (name, data) in enumerate(models_results.items()):
        vals = [data.get(k, 0) for k in keys]
        errs = [data.get(k+"_std", 0) for k in keys]
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=name,
               color=colors[i % len(colors)], alpha=0.8, capsize=3)

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys])
    ax.set_title("Baseline vs Domain-Adapted Encoder Comparison")
    ax.legend(fontsize=10)
    ax.set_ylim(0.3, 1.1)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


# ========== 6. 主流程 ==========

def run_evaluation(use_da: bool = False, use_mean_pooling: bool = False,
                 use_real_negatives: bool = True):
    """运行一次完整的 baseline 评估。

    Returns:
        tuple: (results_dict, fold_metrics_list, all_y_true, all_y_prob)
    """
    t_start = time.time()

    encoder_type = "DA" if use_da else "Original"
    pooling_type = "CLS+Mean" if use_mean_pooling else "CLS-only"
    neg_type = "Real" if use_real_negatives else "Generated"

    print(f"\n{'='*60}")
    print(f"评估配置: Encoder={encoder_type}, Pooling={pooling_type}, Negatives={neg_type}")
    print("="*60)

    # --- 加载数据 ---
    positives = load_hsa_binding()
    print(f"[数据] HSA 结合肽正样本: {len(positives)} 条")

    # 尝试加载真实负样本
    real_positives, real_negatives = load_balanced_data()

    # 如果需要生成负样本，加载候选
    neg_candidates = []
    if not use_real_negatives or len(real_negatives) == 0:
        neg_candidates = load_negative_candidates()
        print(f"[数据] 负样本候选: {len(neg_candidates)} 条")

    all_pos_seqs = set(p["peptide_seq"] for p in positives)

    # --- MMseqs2 聚类划分 ---
    print(f"\n=== MMseqs2 肽序列聚类 (min_id=0.40) ===")
    peptide_seqs = [p["peptide_seq"] for p in positives]
    cluster_labels = cluster_peptides_faiss_style(peptide_seqs, min_id=0.40)
    unique_clusters = len(set(cluster_labels))
    print(f"[聚类] {unique_clusters} 个簇 / {len(positives)} 条样本")

    for i, p in enumerate(positives):
        p["cluster"] = cluster_labels[i]

    cluster_counter = Counter(cluster_labels)
    min_cluster_size = min(cluster_counter.values())

    if min_cluster_size < N_FOLDS:
        print(f"[信息] 最小簇大小({min_cluster_size}) < {N_FOLDS}，使用普通 KFold 划分")
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        use_stratify = False
        pseudo_y = None
    else:
        unique_cluster_list = sorted(set(cluster_labels))
        cluster_to_label = {c: i for i, c in enumerate(unique_cluster_list)}
        pseudo_y = np.array([cluster_to_label[c] for c in cluster_labels])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        use_stratify = True
        print(f"[信息] 使用 Stratified Cluster CV (簇数={unique_clusters}, 最小簇={min_cluster_size})")

    # 加载 ESM-2
    model, tokenizer = load_esm2_model(use_da=use_da)

    # --- 逐 fold 训练 & 评估 ---
    fold_results = []
    all_test_y_true = []
    all_test_y_prob = []
    all_neg_sources = []

    for fold_idx, (train_idx, test_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify else kf.split(positives), 1):
        print(f"\n{'='*50}")
        print(f"Fold {fold_idx}/{N_FOLDS}  train={len(train_idx)}  test={len(test_idx)}")

        pos_train = [positives[i] for i in train_idx]
        pos_test  = [positives[i] for i in test_idx]

        # 负样本策略
        if use_real_negatives and len(real_negatives) > 0:
            # 使用真实负样本，按 fold 分配
            n_neg_total = len(real_negatives)
            neg_per_fold = n_neg_total // N_FOLDS
            neg_start = (fold_idx - 1) * neg_per_fold
            neg_end = neg_start + neg_per_fold if fold_idx < N_FOLDS else n_neg_total

            neg_train = real_negatives[:neg_start] + real_negatives[neg_end:]
            neg_test  = real_negatives[neg_start:neg_end]

            # 负样本中的来源统计
            test_neg_sources = [n.get("neg_source", "unknown") for n in neg_test]
            lit_count = sum(1 for s in test_neg_sources if s == "literature_negative")
            pep_count = sum(1 for s in test_neg_sources if s == "pepbdb_non_albumin")
            print(f"  负样本: train={len(neg_train)}, test={len(neg_test)} (lit={lit_count}, pep={pep_count})")
        else:
            # 生成负样本
            neg_train = generate_negatives_for_fold(pos_train, neg_candidates, all_pos_seqs, len(pos_train))
            neg_test  = generate_negatives_for_fold(pos_test,  neg_candidates, all_pos_seqs, len(pos_test))
            print(f"  负样本: train={len(neg_train)} (生成), test={len(neg_test)} (生成)")

        train_pairs = pos_train + neg_train
        test_pairs  = pos_test  + neg_test

        # 提取嵌入
        X_train = extract_pair_embeddings(train_pairs, model, tokenizer,
                                         f"fold{fold_idx} train", use_mean_pooling)
        X_test  = extract_pair_embeddings(test_pairs,  model, tokenizer,
                                         f"fold{fold_idx} test", use_mean_pooling)

        y_train = np.array([1]*len(pos_train) + [0]*len(neg_train))
        y_test  = np.array([1]*len(pos_test)  + [0]*len(neg_test))

        # 训练 LogReg
        clf = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        # 评估
        test_prob = clf.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, test_prob)
        print(f"  test AUROC={test_metrics['auroc']:.4f}  "
              f"AUPR={test_metrics['aupr']:.4f}  "
              f"F1={test_metrics['f1']:.4f}  "
              f"Acc={test_metrics['accuracy']:.4f}")

        fold_results.append(test_metrics)
        all_test_y_true.extend(y_test.tolist())
        all_test_y_prob.extend(test_prob.tolist())

        # 记录负样本来源用于分析
        if use_real_negatives and len(real_negatives) > 0:
            all_neg_sources.extend(test_neg_sources)

    # 释放显存
    del model
    torch.cuda.empty_cache()

    # --- 汇总结果 ---
    all_test_y_true = np.array(all_test_y_true)
    all_test_y_prob = np.array(all_test_y_prob)

    print(f"\n{'='*50}")
    print(f"=== 5-Fold CV 汇总 ({encoder_type}, {pooling_type}) ===")
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}"
              f"  (min={np.min(vals):.4f}  max={np.max(vals):.4f})")

    # 按来源分析（仅当使用真实负样本时）
    if use_real_negatives and all_neg_sources:
        from collections import defaultdict
        lit_probs = [p for p, s in zip(all_test_y_prob, all_neg_sources) if s == "literature_negative"]
        pep_probs = [p for p, s in zip(all_test_y_prob, all_neg_sources) if s == "pepbdb_non_albumin"]
        if lit_probs:
            print(f"\n[按来源分析]")
            print(f"  文献负样本 (n={len(lit_probs)}): mean_prob={np.mean(lit_probs):.3f}, std={np.std(lit_probs):.3f}")
            print(f"  PepBDB负样本 (n={len(pep_probs)}): mean_prob={np.mean(pep_probs):.3f}, std={np.std(pep_probs):.3f}")

    # 聚合 test 指标
    agg_metrics = compute_metrics(all_test_y_true, all_test_y_prob)
    print(f"\n聚合 test 集 ({len(all_test_y_true)} 样本):")
    for k, v in agg_metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    # 构建结果字典
    results = {
        "description": f"Baseline {'DA' if use_da else 'Original'} ESM-2 650M (frozen) + LogisticRegression, "
                       f"features={pooling_type}, negatives={'real' if use_real_negatives else 'generated'}",
        "n_folds":       N_FOLDS,
        "n_pos_total":   len(positives),
        "n_neg_candidates": len(neg_candidates) if neg_candidates else len(real_negatives),
        "n_unique_clusters": unique_clusters,
        "fold_metrics":  fold_results,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
            "min":  float(np.min([r[key] for r in fold_results])),
            "max":  float(np.max([r[key] for r in fold_results])),
        } for key in keys},
        "aggregated_test_metrics": agg_metrics,
    }

    total_time = time.time() - t_start
    print(f"\n单次评估耗时: {total_time/60:.1f} min")

    return results, fold_results, all_test_y_true, all_test_y_prob


def main():
    parser = argparse.ArgumentParser(description="Baseline ESM-2 Evaluation v2")
    parser.add_argument("--use-da", action="store_true",
                        help="使用 Domain-Adapted encoder (默认: 原始 ESM-2)")
    parser.add_argument("--use-mean-pooling", action="store_true",
                        help="使用 CLS+mean pooling 特征 (默认: CLS-only)")
    parser.add_argument("--use-generated-negs", action="store_true",
                        help="使用生成的负样本 (默认: 使用真实负样本 hsa_balanced_train.csv)")
    parser.add_argument("--compare-all", action="store_true",
                        help="运行全部 4 种配置对比")
    args = parser.parse_args()

    if args.compare_all:
        # 运行全部 4 种组合对比
        print("\n" + "="*70)
        print("运行全部 4 种配置对比")
        print("="*70)

        all_results = {}

        configs = [
            ("Original+CLS", False, False, True),
            ("Original+CLS+Mean", False, True, True),
            ("DA+CLS", True, False, True),
            ("DA+CLS+Mean", True, True, True),
        ]

        for name, use_da, use_mean, use_real in configs:
            print(f"\n{'='*70}")
            print(f"配置: {name}")
            print("="*70)

            results, _, _, _ = run_evaluation(
                use_da=use_da,
                use_mean_pooling=use_mean,
                use_real_negatives=use_real
            )

            all_results[name] = {
                k: results["cv_summary"][k]["mean"] for k in ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
            }
            for k in ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]:
                all_results[name][k+"_std"] = results["cv_summary"][k]["std"]

            # 保存单独结果
            suffix = name.lower().replace("+", "_")
            with open(OUT_DIR / f"baseline_v2_{suffix}_metrics.json", "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        # 打印对比表
        print(f"\n{'='*70}")
        print("=== 4 配置对比汇总 ===")
        print(f"{'Metric':>12s}  {'Orig+CLS':>12s}  {'Orig+Mean':>12s}  {'DA+CLS':>12s}  {'DA+Mean':>12s}")
        for k in ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]:
            vals = [all_results[name][k] for name in all_results.keys()]
            print(f"{k:>12s}  {vals[0]:>12.4f}  {vals[1]:>12.4f}  {vals[2]:>12.4f}  {vals[3]:>12.4f}")

        # 绘制对比图
        plot_comparison_bar(all_results, str(OUT_DIR / "baseline_v2_all_configs_comparison.png"))

    else:
        # 单次运行
        results, fold_results, all_y_true, all_y_prob = run_evaluation(
            use_da=args.use_da,
            use_mean_pooling=args.use_mean_pooling,
            use_real_negatives=not args.use_generated_negs
        )

        # 保存结果
        suffix = "da" if args.use_da else "original"
        suffix += "_mean" if args.use_mean_pooling else "_cls"
        suffix += "_realnegs" if not args.use_generated_negs else "_gennegs"
        out_prefix = str(OUT_DIR / f"baseline_v2_{suffix}")

        with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n[保存] {out_prefix}_metrics.json")

        # 绘图
        title = f"{'DA' if args.use_da else 'Original'} ESM-2"
        plot_curves(fold_results, out_prefix, title)
        plot_aggregate_curves(all_y_true, all_y_prob, out_prefix, title)


if __name__ == "__main__":
    main()
