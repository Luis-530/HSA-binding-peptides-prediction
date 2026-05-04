#!/usr/bin/env python3
"""13-train-with-negative.py — 结合真实阴性数据微调 ESM-2（HSA 结合肽分类）。

与 11-finetune-esm2.py 的区别:
  - 使用真实阴性数据（data-negative.csv 中手工标注的非结合肽）
  - 不再使用打乱生成的负样本
  - 数据更真实，评估更可靠

输入:
  - hsa_data/dataset/hsa_peptides_labeled.csv  — 12号脚本生成的带标签数据

输出:
  - eval_results/finetuned_with_negative_esm2_metrics.json
  - eval_results/finetuned_with_negative_esm2_comparison.png
  - models/esm2_650m_finetuned_neg/  (每 fold 最佳权重)
"""
import csv, json, math, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, precision_recall_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ========== 路径配置 ==========
BASE      = Path(".")
DATA_DIR  = BASE / "hsa_data" / "dataset"
MODEL_DIR = BASE / "models" / "esm2_650m"
OUT_DIR   = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR  = BASE / "models" / "esm2_650m_finetuned_neg"; CKPT_DIR.mkdir(parents=True, exist_ok=True)
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

# ========== 随机种子 ==========
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ========== 超参数 ==========
SEQ_MAX_LEN          = 1024
HIDDEN_DIM            = 1280
LR_HEAD               = 1e-2
LR_ENCODER            = 5e-6
WEIGHT_DECAY          = 0.01
WARMUP_RATIO          = 0.1
N_EPOCHS_HEAD         = 10
N_EPOCHS_UNFREEZE     = 20
UNFREEZE_EVERY        = 5
MICRO_BATCH_SIZE      = 4
GRAD_ACCUM_STEPS      = 8
N_FOLDS               = 5
EARLY_STOP_PATIENCE   = 5
CLIP_GRAD             = 1.0
USE_AMP               = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")


# ========== 1. 数据加载 ==========

def load_labeled_data():
    """加载 12号脚本生成的带标签数据。"""
    path = DATA_DIR / "hsa_peptides_labeled.csv"
    if not path.exists():
        print(f"[!] 未找到 {path}，请先运行 12-process-negative-data.py")
        sys.exit(1)

    positives, negatives = [], []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "pdb_id":         r["pdb_id"],
                "peptide_chain":  r["peptide_chain"],
                "peptide_seq":    r["peptide_seq"],
                "peptide_len":    int(r["peptide_len"]),
                "receptor_seq":   r["receptor_seq"],
                "source":         r.get("source", "unknown"),
                "source_url":     r.get("source_url", ""),
                "label":          int(r["label"]),
            }
            if row["label"] == 1:
                positives.append(row)
            else:
                negatives.append(row)

    return positives, negatives


# ========== 2. MMseqs2 聚类 ==========

def cluster_peptides(peptide_seqs, min_id=0.40):
    tmp = Path(tempfile.mkdtemp(prefix="mmseqs_pep_"))
    fasta = tmp / "peptides.fasta"
    db    = tmp / "pep_db"
    clust = tmp / "pep_clust"

    with open(fasta, "w", encoding="utf-8") as f:
        for i, seq in enumerate(peptide_seqs):
            f.write(f">pep_{i}\n{seq}\n")

    cmd = [MMSEQS_BIN, "easy-cluster",
           str(fasta), str(db), str(clust),
           "--min-seq-id", str(min_id), "-s", "5",
           "--cov-mode", "1", "--cluster-mode", "1"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return list(range(len(peptide_seqs)))

    tsv_candidates = [
        clust / "clust_cluster.tsv",
        clust / "cluster.tsv",
    ]
    cluster_tsv = next((p for p in tsv_candidates if p.exists()), None)
    if cluster_tsv is None:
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
                for m in members:
                    label_map[int(m)] = rep_idx
            except ValueError:
                pass

    for i in range(len(peptide_seqs)):
        label_map.setdefault(i, i)

    shutil.rmtree(tmp, ignore_errors=True)
    return [label_map[i] for i in range(len(peptide_seqs))]


# ========== 3. Dataset & Model ==========

class PairTokenizerSimple:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_token = self.tokenizer.pad_token or "<pad>"

    def encode(self, receptor_seq, peptide_seq, max_len=SEQ_MAX_LEN):
        combined = f"{receptor_seq}{self.pad_token}{peptide_seq}"
        enc = self.tokenizer(
            combined, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_len, add_special_tokens=True,
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


class BindingDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, tokenizer):
        self.pairs = pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p = self.pairs[idx]
        ids, mask = self.tokenizer.encode(p["receptor_seq"], p["peptide_seq"])
        label = p["label"]
        return ids, mask, label


def collate_fn(batch):
    ids_batch  = torch.stack([b[0] for b in batch])
    mask_batch = torch.stack([b[1] for b in batch])
    labels     = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    return ids_batch, mask_batch, labels


class ESM2BindingClassifier(nn.Module):
    def __init__(self, model_dir, freeze_encoder=True):
        from transformers import AutoModel
        super().__init__()
        self.esm = AutoModel.from_pretrained(str(model_dir))
        hidden = self.esm.config.hidden_size

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.esm.parameters():
            p.requires_grad = False

    def unfreeze_last_k_layers(self, k):
        encoder = self.esm.encoder.layer
        total = len(encoder)
        for i in range(total - k, total):
            for p in encoder[i].parameters():
                p.requires_grad = True

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]
        cls_vec = last_hidden[:, 0, :]
        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)
        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        logits = self.head(combined).squeeze(-1)
        return logits


# ========== 4. 训练工具 ==========

def get_scheduler(optimizer, total_steps, warmup_steps):
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-7)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc":      float(roc_auc_score(y_true, y_prob)),
        "aupr":       float(average_precision_score(y_true, y_prob)),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "precision":   float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":      float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_epoch(model, loader, optimizer, scheduler, scaler, device, grad_accum, clip_grad):
    model.train()
    total_loss, n_samples = 0.0, 0
    optimizer.zero_grad()

    for step, (ids, mask, labels) in enumerate(loader):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)

        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels) / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum * labels.size(0)
        n_samples += labels.size(0)

    return total_loss / n_samples


@torch.no_grad()
def eval_model(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []

    for ids, mask, labels in loader:
        ids, mask = ids.to(device), mask.to(device)
        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_labels), np.array(all_probs)


def finetune_one_fold(train_pairs, val_pairs, fold_idx, tokenizer, best_ckpt_dir):
    print(f"\n{'='*50}")
    print(f"Fold {fold_idx}  train={len(train_pairs)}  val={len(val_pairs)}")

    # 统计正负样本
    n_pos_train = sum(1 for p in train_pairs if p["label"] == 1)
    n_neg_train = sum(1 for p in train_pairs if p["label"] == 0)
    n_pos_val   = sum(1 for p in val_pairs if p["label"] == 1)
    n_neg_val   = sum(1 for p in val_pairs if p["label"] == 0)
    print(f"  正/负样本: train={n_pos_train}/{n_neg_train}  val={n_pos_val}/{n_neg_val}")

    train_ds = BindingDataset(train_pairs, tokenizer)
    val_ds   = BindingDataset(val_pairs, tokenizer)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    model = model.to(DEVICE)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.1f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc, no_improve, history = 0.0, 0, []

    # 阶段1: 仅训练分类头
    print(f"\n  [阶段1] 训练分类头 ({N_EPOCHS_HEAD} epochs)")
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * N_EPOCHS_HEAD
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    for epoch in range(N_EPOCHS_HEAD):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_HEAD}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1
        history.append({"epoch": epoch+1, "phase": 1, **metrics})

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] 阶段1 epoch {epoch+1}")
            break

    # 阶段2: 逐步解冻
    print(f"\n  [阶段2] 逐步解冻微调 ({N_EPOCHS_UNFREEZE} epochs)")
    n_encoder_layers = len(model.esm.encoder.layer)
    n_unfrozen = 0

    for epoch in range(N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)
            optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=LR_ENCODER * (0.5 ** (n_unfrozen - 1)), weight_decay=WEIGHT_DECAY)
            total_steps2 = len(train_loader) // GRAD_ACCUM_STEPS * (N_EPOCHS_UNFREEZE - epoch)
            warmup2 = max(1, int(total_steps2 * WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, total_steps2, warmup2)
            n_now = sum(1 for p in model.parameters() if p.requires_grad)
            print(f"    [解冻] epoch {epoch+1} 解冻 {n_unfrozen} 层  可训练: {n_now/1e6:.1f}M")

        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_UNFREEZE}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1
        history.append({"epoch": epoch+1, "phase": 2, **metrics})

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"    [早停] 阶段2 epoch {epoch+1}")
            break

    # 加载最佳，最终评估
    model.load_state_dict(torch.load(best_ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)
    print(f"  [最佳] AUROC={final_metrics['auroc']:.4f}  AUPR={final_metrics['aupr']:.4f}")

    # 保存预测结果
    np.savez(best_ckpt_dir / f"fold{fold_idx}_val_predictions.npz",
             y_true=y_true, y_prob=y_prob)

    del model
    torch.cuda.empty_cache()
    return final_metrics, history, y_true, y_prob


# ========== 5. 绘图 ==========

def plot_comparison(baseline, finetuned, finetuned_neg, out_prefix):
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    labels = ["Baseline\n(frozen)", "Fine-tuned\n(generated neg)", "Fine-tuned\n(real neg)"]
    colors = ["steelblue", "darkorange", "forestgreen"]

    x = np.arange(len(keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, (data, label, color) in enumerate(zip([baseline, finetuned, finetuned_neg], labels, colors)):
        vals = [data[k] for k in keys]
        errs = [data.get(k+"_std", 0) for k in keys]
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=label, color=color, alpha=0.8, capsize=3)
        for j, (v, e) in enumerate(zip(vals, errs)):
            ax.text(j + offset, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=7)

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys])
    ax.set_title("ESM-2 HSA Binding Prediction: Baseline vs Fine-tuned (5-fold CV)")
    ax.legend()
    ax.set_ylim(0.4, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(f"{out_prefix}_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_prefix}_comparison.png")


def plot_curves(y_true, y_prob, out_prefix):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auroc, aupr = roc_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC={auroc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, label=f"AUPR={aupr:.3f}")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", lw=1, label="Random")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.savefig(f"{out_prefix}_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ========== 6. 主流程 ==========

def main():
    t_start = time.time()

    # 加载数据
    positives, negatives = load_labeled_data()
    print(f"[数据] 正样本: {len(positives)} 条  负样本: {len(negatives)} 条")

    # 合并用于聚类
    all_pairs = positives + negatives
    peptide_seqs = [p["peptide_seq"] for p in all_pairs]

    # 聚类（仅正样本用于 stratify）
    print(f"\n=== MMseqs2 聚类 ===")
    pos_seqs = [p["peptide_seq"] for p in positives]
    pos_clusters = cluster_peptides(pos_seqs, min_id=0.40)
    print(f"[聚类] 正样本: {len(set(pos_clusters))} 个簇 / {len(positives)} 条")

    for i, p in enumerate(positives):
        p["cluster"] = pos_clusters[i]

    # 5-fold CV（基于正样本的聚类划分）
    from sklearn.model_selection import KFold
    cluster_counter = Counter(pos_clusters)
    min_cluster_size = min(cluster_counter.values())
    use_stratify = min_cluster_size >= N_FOLDS

    if use_stratify:
        unique_clusters = sorted(set(pos_clusters))
        cluster_to_label = {c: i for i, c in enumerate(unique_clusters)}
        pseudo_y = np.array([cluster_to_label[p["cluster"]] for p in positives])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        print(f"[信息] 使用 Stratified Cluster CV")
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pseudo_y = None
        print(f"[信息] 使用普通 KFold")

    # 初始化 tokenizer
    tokenizer = PairTokenizerSimple(MODEL_DIR)

    fold_results, all_y_true, all_y_prob = [], [], []
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    for fold_idx, (train_pos_idx, val_pos_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify else kf.split(positives), 1):

        # 划分正样本
        pos_train = [positives[i] for i in train_pos_idx]
        pos_val   = [positives[i] for i in val_pos_idx]

        # 负样本按比例划分（保持与正样本相同的 fold 比例）
        n_neg = len(negatives)
        neg_split_idx = int(n_neg * len(train_pos_idx) / len(positives))
        neg_train = negatives[:neg_split_idx] + negatives[neg_split_idx + n_neg // N_FOLDS:]
        neg_val   = negatives[neg_split_idx:neg_split_idx + n_neg // N_FOLDS]

        # 合并阴阳性样本
        train_pairs = pos_train + neg_train
        val_pairs   = pos_val   + neg_val

        best_dir = CKPT_DIR / f"fold{fold_idx}"
        best_dir.mkdir(parents=True, exist_ok=True)

        metrics, _, y_true, y_prob = finetune_one_fold(
            train_pairs, val_pairs, fold_idx, tokenizer, best_dir
        )
        fold_results.append(metrics)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())

    # 汇总
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    print(f"\n{'='*50}")
    print("=== 5-Fold CV 汇总 (含真实阴性数据) ===")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    agg_metrics = compute_metrics(all_y_true, all_y_prob)
    print(f"\n聚合 test ({len(all_y_true)} 样本):")
    for k, v in agg_metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    # 保存结果
    out_prefix = str(OUT_DIR / "finetuned_with_negative_esm2")
    results = {
        "description": "Fine-tuned ESM-2 with real negative data (data-negative.csv)",
        "n_folds": N_FOLDS,
        "n_pos": len(positives),
        "n_neg": len(negatives),
        "hyperparameters": {
            "lr_head": LR_HEAD, "lr_encoder": LR_ENCODER,
            "n_epochs_head": N_EPOCHS_HEAD, "n_epochs_unfreeze": N_EPOCHS_UNFREEZE,
            "batch_size": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
        },
        "fold_metrics": fold_results,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
        } for key in keys},
        "aggregated_test_metrics": agg_metrics,
    }
    with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {out_prefix}_metrics.json")

    # 绘图对比（加载基线和之前微调结果）
    baseline_path = OUT_DIR / "baseline_esm2_no_finetune_metrics.json"
    finetuned_path = OUT_DIR / "finetuned_esm2_metrics.json"

    baseline = {"auroc": 0.9, "aupr": 0.9}  # 默认占位
    finetuned = {"auroc": 0.9, "aupr": 0.9}

    if baseline_path.exists():
        with open(baseline_path, encoding="utf-8") as f:
            bm = json.load(f)
        baseline = {k: bm["cv_summary"][k]["mean"] for k in keys}
        baseline.update({k+"_std": bm["cv_summary"][k]["std"] for k in keys})

    if finetuned_path.exists():
        with open(finetuned_path, encoding="utf-8") as f:
            fm = json.load(f)
        finetuned = {k: fm["cv_summary"][k]["mean"] for k in keys}
        finetuned.update({k+"_std": fm["cv_summary"][k]["std"] for k in keys})

    finetuned_neg = {k: results["cv_summary"][k]["mean"] for k in keys}
    finetuned_neg.update({k+"_std": results["cv_summary"][k]["std"] for k in keys})

    plot_comparison(baseline, finetuned, finetuned_neg, out_prefix)
    plot_curves(all_y_true, all_y_prob, out_prefix)

    total_time = time.time() - t_start
    print(f"\n总计耗时: {total_time/60:.1f} min")


if __name__ == "__main__":
    main()
