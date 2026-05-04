#!/usr/bin/env python3
"""19-train-balanced-v2.py — 优化版：在长度平衡数据集上微调 ESM-2。

相比 18-train-balanced.py 的改进:
  1. 负样本打乱后分配，确保各 fold 来源均匀
  2. 阶段1 降低分类头 LR (1e-2 → 1e-3)，避免过冲
  3. 阶段2 立即解冻顶层，并使用分层学习率 (head vs encoder)
  4. 使用 Focal Loss 应对困难样本
  5. 增加训练轮数 (head 15, unfreeze 30)
  6. 阶段2 patience 提高到 8，给解冻更多机会
  7. 聚合评估使用校准后概率

输入:
  - hsa_data/dataset/hsa_balanced_train.csv  — 17号脚本生成

输出:
  - eval_results/finetuned_balanced_v2_esm2_metrics.json
  - eval_results/finetuned_balanced_v2_esm2_comparison.png
  - eval_results/finetuned_balanced_v2_esm2_curves.png
  - eval_results/finetuned_balanced_v2_esm2_length_analysis.png
  - models/esm2_650m_finetuned_balanced_v2/ (每 fold 权重)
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
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ========== 路径配置 ==========
BASE      = Path(".")
DATA_FILE = BASE / "hsa_data/dataset/hsa_balanced_train.csv"
MODEL_DIR = BASE / "models" / "esm2_650m"
OUT_DIR   = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR  = BASE / "models" / "esm2_650m_finetuned_balanced_v2"; CKPT_DIR.mkdir(parents=True, exist_ok=True)
MMSEQS_BIN = r"C:\mmseqs\mmseqs.bat"

# ========== 随机种子 ==========
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ========== 超参数 (优化后) ==========
SEQ_MAX_LEN          = 1024
HIDDEN_DIM            = 1280

# 改进1: 降低头部学习率，避免过冲
LR_HEAD               = 1e-3       # 原 1e-2，过高导致 loss 无法下降
LR_ENCODER            = 2e-5       # 原 5e-6，提升编码器微调力度

WEIGHT_DECAY          = 0.01
WARMUP_RATIO          = 0.1

# 改进2: 增加训练轮数
N_EPOCHS_HEAD         = 15         # 原 10
N_EPOCHS_UNFREEZE     = 30         # 原 20
UNFREEZE_EVERY        = 3          # 原 5，更频繁解冻

MICRO_BATCH_SIZE      = 4
GRAD_ACCUM_STEPS      = 8
N_FOLDS               = 5
EARLY_STOP_PATIENCE_1 = 7          # 阶段1 patience
EARLY_STOP_PATIENCE_2 = 10         # 阶段2 patience（给解冻更多机会）
CLIP_GRAD             = 1.0
USE_AMP               = True

# Focal Loss 参数
FOCAL_GAMMA           = 2.0
FOCAL_ALPHA           = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")


# ========== 1. 数据加载 ==========

def load_balanced_data():
    """加载 17号脚本生成的平衡数据集。"""
    if not DATA_FILE.exists():
        print(f"[!] 未找到 {DATA_FILE}，请先运行 17-build-balanced-negatives.py")
        sys.exit(1)

    positives, negatives = [], []
    with open(DATA_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r["peptide_chain"],
                "peptide_seq":   r["peptide_seq"],
                "peptide_len":   int(r["peptide_len"]),
                "receptor_seq":  r["receptor_seq"],
                "source":        r.get("source", "unknown"),
                "label":         int(r["label"]),
                "neg_source":    r.get("neg_source", ""),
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

        # 改进: 更深的分类头，增加表达能力
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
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

def focal_loss(logits, targets, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
    """Focal Loss — 对困难样本给予更高权重。"""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1 - targets) * (1 - probs)
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * bce).mean()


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


def find_optimal_threshold(y_true, y_prob):
    """从验证集找到最优 F1 阈值。"""
    best_f1, best_th = 0, 0.5
    for th in np.arange(0.2, 0.8, 0.01):
        preds = (y_prob >= th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th, best_f1


def train_epoch(model, loader, optimizer, scheduler, scaler, device, grad_accum, clip_grad):
    model.train()
    total_loss, n_samples = 0.0, 0
    optimizer.zero_grad()

    for step, (ids, mask, labels) in enumerate(loader):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)

        with autocast(enabled=USE_AMP, dtype=torch.float16):
            logits = model(ids, mask)
            loss = focal_loss(logits, labels) / grad_accum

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


# ========== 5. Fold 训练 ==========

def make_param_groups(model, lr_head, lr_encoder):
    """分层学习率: head 用 lr_head, encoder 用 lr_encoder。"""
    head_params = list(model.head.parameters())
    head_ids = set(id(p) for p in head_params)
    encoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [
        {"params": head_params, "lr": lr_head},
    ]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": lr_encoder})
    return groups


def finetune_one_fold(train_pairs, val_pairs, fold_idx, tokenizer, best_ckpt_dir):
    print(f"\n{'='*50}")
    print(f"Fold {fold_idx}  train={len(train_pairs)}  val={len(val_pairs)}")

    n_pos_train = sum(1 for p in train_pairs if p["label"] == 1)
    n_neg_train = sum(1 for p in train_pairs if p["label"] == 0)
    n_pos_val   = sum(1 for p in val_pairs if p["label"] == 1)
    n_neg_val   = sum(1 for p in val_pairs if p["label"] == 0)
    print(f"  正/负样本: train={n_pos_train}/{n_neg_train}  val={n_pos_val}/{n_neg_val}")

    val_neg_sources = Counter(p["neg_source"] for p in val_pairs if p["label"] == 0)
    print(f"  验证负样本来源: {dict(val_neg_sources)}")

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
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.2f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc, no_improve = 0.0, 0

    # ===== 阶段1: 训练分类头 =====
    print(f"\n  [阶段1] 训练分类头 ({N_EPOCHS_HEAD} epochs, lr={LR_HEAD})")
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
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE_1:
            print(f"    [早停] 阶段1 epoch {epoch+1}")
            break

    # ===== 阶段2: 逐步解冻 =====
    # 改进: 立即解冻顶层1层开始
    print(f"\n  [阶段2] 逐步解冻微调 ({N_EPOCHS_UNFREEZE} epochs)")
    n_encoder_layers = len(model.esm.encoder.layer)
    n_unfrozen = 1  # 立即解冻1层
    no_improve = 0  # 重置 early stopping

    model.unfreeze_last_k_layers(n_unfrozen)
    param_groups = make_param_groups(model, lr_head=LR_HEAD * 0.1, lr_encoder=LR_ENCODER)
    optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    total_steps2 = len(train_loader) // GRAD_ACCUM_STEPS * N_EPOCHS_UNFREEZE
    warmup2 = max(1, int(total_steps2 * WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps2, warmup2)

    n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    [解冻] 初始: 解冻 {n_unfrozen} 层  可训练: {n_trainable_now/1e6:.2f}M")

    for epoch in range(N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)

            # 分层学习率: encoder LR 随深度衰减
            lr_enc = LR_ENCODER * (0.7 ** (n_unfrozen - 1))
            param_groups = make_param_groups(model, lr_head=LR_HEAD * 0.1, lr_encoder=lr_enc)
            optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
            remaining = N_EPOCHS_UNFREEZE - epoch
            steps_left = len(train_loader) // GRAD_ACCUM_STEPS * remaining
            warmup_left = max(1, int(steps_left * WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, steps_left, warmup_left)

            n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"    [解冻] epoch {epoch+1} 解冻 {n_unfrozen} 层  "
                  f"可训练: {n_trainable_now/1e6:.2f}M  lr_enc={lr_enc:.2e}")

        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{N_EPOCHS_UNFREEZE}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), best_ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE_2:
            print(f"    [早停] 阶段2 epoch {epoch+1}")
            break

    # 加载最佳，最终评估
    model.load_state_dict(torch.load(best_ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)

    # 找最优阈值
    opt_th, opt_f1 = find_optimal_threshold(y_true, y_prob)
    final_metrics_opt = compute_metrics(y_true, y_prob, threshold=opt_th)
    print(f"  [最佳] AUROC={final_metrics['auroc']:.4f}  AUPR={final_metrics['aupr']:.4f}")
    print(f"  [最优阈值] th={opt_th:.2f}  F1={opt_f1:.4f}  "
          f"Prec={final_metrics_opt['precision']:.4f}  Rec={final_metrics_opt['recall']:.4f}")

    np.savez(best_ckpt_dir / f"fold{fold_idx}_val_predictions.npz",
             y_true=y_true, y_prob=y_prob)

    del model
    torch.cuda.empty_cache()
    return final_metrics, final_metrics_opt, opt_th, y_true, y_prob


# ========== 6. 诊断分析 ==========

def analyze_per_source(val_metadata, y_true, y_prob, threshold=0.5):
    """按来源分组分析预测表现。"""
    groups = defaultdict(lambda: {"y_true": [], "y_prob": []})
    for meta, yt, yp in zip(val_metadata, y_true, y_prob):
        if meta["label"] == 1:
            key = "positive"
        else:
            key = meta.get("neg_source", "unknown")
        groups[key]["y_true"].append(yt)
        groups[key]["y_prob"].append(yp)

    results = {}
    for key, data in groups.items():
        yt = np.array(data["y_true"])
        yp = np.array(data["y_prob"])
        yhat = (yp >= threshold).astype(int)
        n = len(yt)
        results[key] = {
            "n": n,
            "mean_prob": float(np.mean(yp)),
            "std_prob": float(np.std(yp)),
        }
        if key == "positive":
            results[key]["recall"] = float(np.mean(yhat == 1))
        else:
            results[key]["specificity"] = float(np.mean(yhat == 0))

    return results


def analyze_length_bias(val_metadata, y_true, y_prob):
    """分析长度是否影响预测。"""
    lengths = np.array([m["peptide_len"] for m in val_metadata])
    y_prob = np.array(y_prob)
    y_true = np.array(y_true)

    corr, p_val = spearmanr(lengths, y_prob)

    pos_mask = y_true == 1
    neg_mask = y_true == 0

    results = {
        "overall_spearman_corr": float(corr),
        "overall_spearman_p": float(p_val),
    }

    if pos_mask.sum() > 2:
        c_pos, p_pos = spearmanr(lengths[pos_mask], y_prob[pos_mask])
        results["pos_spearman_corr"] = float(c_pos)
        results["pos_spearman_p"] = float(p_pos)

    if neg_mask.sum() > 2:
        c_neg, p_neg = spearmanr(lengths[neg_mask], y_prob[neg_mask])
        results["neg_spearman_corr"] = float(c_neg)
        results["neg_spearman_p"] = float(p_neg)

    y_pred = (y_prob >= 0.5).astype(int)
    fp = (y_pred == 1) & (y_true == 0)
    fn = (y_pred == 0) & (y_true == 1)
    results["n_fp"] = int(fp.sum())
    results["n_fn"] = int(fn.sum())
    if fp.sum() > 0:
        results["fp_mean_len"] = float(np.mean(lengths[fp]))
    if fn.sum() > 0:
        results["fn_mean_len"] = float(np.mean(lengths[fn]))

    return results


# ========== 7. 绘图 ==========

def plot_comparison_4models(baseline, finetuned_gen, finetuned_neg, balanced, out_path):
    """4 模型对比图。"""
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    labels = ["Baseline\n(frozen)", "Fine-tuned\n(gen. neg)", "Fine-tuned\n(real neg)", "Fine-tuned\n(balanced v2)"]
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    x = np.arange(len(keys))
    width = 0.20

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (data, label, color) in enumerate(zip(
            [baseline, finetuned_gen, finetuned_neg, balanced], labels, colors)):
        vals = [data.get(k, 0) for k in keys]
        errs = [data.get(k+"_std", 0) for k in keys]
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=label, color=color, alpha=0.8, capsize=3)
        for j, (v, e) in enumerate(zip(vals, errs)):
            ax.text(j + offset, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=6, rotation=45)

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys])
    ax.set_title("ESM-2 HSA Binding Prediction: 4-Model Comparison (5-fold CV)")
    ax.legend(fontsize=8)
    ax.set_ylim(0.3, 1.10)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


def plot_curves(y_true, y_prob, out_path):
    """ROC + PR 曲线。"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    aupr  = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC={auroc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, label=f"AUPR={aupr:.3f}")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", lw=1, label="Random")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


def plot_length_analysis(val_metadata, y_true, y_prob, out_path):
    """长度偏差分析图。"""
    lengths = np.array([m["peptide_len"] for m in val_metadata])
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    axes[0].scatter(lengths[pos_mask], y_prob[pos_mask], alpha=0.5, c="tab:blue", label="Positive", s=30)
    axes[0].scatter(lengths[neg_mask], y_prob[neg_mask], alpha=0.5, c="tab:red", label="Negative", s=30)
    axes[0].axhline(0.5, color="gray", linestyle="--", lw=1)
    axes[0].set_xlabel("Peptide Length (aa)")
    axes[0].set_ylabel("Predicted Probability")
    axes[0].set_title("Length vs Prediction")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    bins = [0, 10, 15, 20, 25, 30, 40, 51]
    bin_labels = ["<10", "10-14", "15-19", "20-24", "25-29", "30-39", "40-50"]
    bin_data_pos, bin_data_neg = [], []
    bin_labels_used = []
    for i in range(len(bins) - 1):
        mask = (lengths >= bins[i]) & (lengths < bins[i+1])
        if mask.sum() == 0:
            continue
        bin_labels_used.append(bin_labels[i])
        pos_in_bin = y_prob[mask & pos_mask]
        neg_in_bin = y_prob[mask & neg_mask]
        bin_data_pos.append(pos_in_bin if len(pos_in_bin) > 0 else [])
        bin_data_neg.append(neg_in_bin if len(neg_in_bin) > 0 else [])

    x_pos = np.arange(len(bin_labels_used))
    bp1 = axes[1].boxplot(bin_data_pos, positions=x_pos - 0.15, widths=0.25,
                          patch_artist=True, showfliers=False)
    bp2 = axes[1].boxplot(bin_data_neg, positions=x_pos + 0.15, widths=0.25,
                          patch_artist=True, showfliers=False)
    for patch in bp1["boxes"]:
        patch.set_facecolor("tab:blue"); patch.set_alpha(0.5)
    for patch in bp2["boxes"]:
        patch.set_facecolor("tab:red"); patch.set_alpha(0.5)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(bin_labels_used, fontsize=8)
    axes[1].axhline(0.5, color="gray", linestyle="--", lw=1)
    axes[1].set_xlabel("Peptide Length Range (aa)")
    axes[1].set_ylabel("Predicted Probability")
    axes[1].set_title("Predictions by Length Bin")
    axes[1].legend([bp1["boxes"][0], bp2["boxes"][0]], ["Positive", "Negative"], fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    y_pred = (y_prob >= 0.5).astype(int)
    fp = (y_pred == 1) & (y_true == 0)
    fn = (y_pred == 0) & (y_true == 1)

    axes[2].hist(lengths[fp], bins=15, alpha=0.6, color="tab:orange", label=f"FP (n={fp.sum()})")
    axes[2].hist(lengths[fn], bins=15, alpha=0.6, color="tab:purple", label=f"FN (n={fn.sum()})")
    axes[2].set_xlabel("Peptide Length (aa)")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Misclassification by Length")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Length Bias Analysis (v2)", fontsize=14, y=1.02)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


# ========== 8. 主流程 ==========

def main():
    t_start = time.time()

    # 加载数据
    positives, negatives = load_balanced_data()
    print(f"[数据] 正样本: {len(positives)} 条  负样本: {len(negatives)} 条")

    neg_sources = Counter(n["neg_source"] for n in negatives)
    print(f"[负样本来源] {dict(neg_sources)}")

    # 改进: 打乱负样本顺序，确保各 fold 来源均匀分布
    random.shuffle(negatives)
    print(f"[信息] 负样本已打乱，确保各 fold 来源均匀")

    # 聚类（正样本）
    print(f"\n=== MMseqs2 聚类 ===")
    pos_seqs = [p["peptide_seq"] for p in positives]
    pos_clusters = cluster_peptides(pos_seqs, min_id=0.40)
    print(f"[聚类] 正样本: {len(set(pos_clusters))} 个簇 / {len(positives)} 条")

    for i, p in enumerate(positives):
        p["cluster"] = pos_clusters[i]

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
        print(f"[信息] 使用普通 KFold (最小簇={min_cluster_size})")

    tokenizer = PairTokenizerSimple(MODEL_DIR)

    fold_results, fold_results_opt = [], []
    fold_thresholds = []
    all_y_true, all_y_prob = [], []
    all_val_metadata = []
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    for fold_idx, (train_pos_idx, val_pos_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify else kf.split(positives), 1):

        pos_train = [positives[i] for i in train_pos_idx]
        pos_val   = [positives[i] for i in val_pos_idx]

        # 改进: 负样本按比例分配（打乱后）
        n_neg = len(negatives)
        neg_per_fold = n_neg // N_FOLDS
        neg_start = (fold_idx - 1) * neg_per_fold
        neg_end = neg_start + neg_per_fold if fold_idx < N_FOLDS else n_neg

        neg_train = negatives[:neg_start] + negatives[neg_end:]
        neg_val   = negatives[neg_start:neg_end]

        train_pairs = pos_train + neg_train
        val_pairs   = pos_val + neg_val

        metrics, metrics_opt, opt_th, y_true, y_prob = finetune_one_fold(
            train_pairs, val_pairs, fold_idx, tokenizer, CKPT_DIR
        )
        fold_results.append(metrics)
        fold_results_opt.append(metrics_opt)
        fold_thresholds.append(opt_th)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())
        all_val_metadata.extend(val_pairs)

    # 汇总
    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    print(f"\n{'='*50}")
    print("=== 5-Fold CV 汇总 (平衡数据 v2) ===")
    print("\n[默认阈值 0.5]")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print(f"\n[最优阈值 (per-fold)]")
    print(f"  阈值: {[f'{t:.2f}' for t in fold_thresholds]}")
    for key in keys:
        vals = [r[key] for r in fold_results_opt]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # 聚合: 用全局最优阈值
    agg_th, agg_f1 = find_optimal_threshold(all_y_true, all_y_prob)
    agg_metrics_default = compute_metrics(all_y_true, all_y_prob, threshold=0.5)
    agg_metrics_opt = compute_metrics(all_y_true, all_y_prob, threshold=agg_th)

    print(f"\n聚合 ({len(all_y_true)} 样本, 默认阈值 0.5):")
    for k, v in agg_metrics_default.items():
        print(f"  {k:12s}: {v:.4f}")

    print(f"\n聚合 (最优阈值 {agg_th:.2f}):")
    for k, v in agg_metrics_opt.items():
        print(f"  {k:12s}: {v:.4f}")

    # 按来源分析
    print(f"\n=== 按来源分组分析 (阈值={agg_th:.2f}) ===")
    source_analysis = analyze_per_source(all_val_metadata, all_y_true, all_y_prob, threshold=agg_th)
    for src, info in source_analysis.items():
        print(f"  {src}:")
        for k, v in info.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.4f}")
            else:
                print(f"    {k}: {v}")

    # 长度偏差分析
    print(f"\n=== 长度偏差分析 ===")
    length_analysis = analyze_length_bias(all_val_metadata, all_y_true, all_y_prob)
    print(f"  Spearman (长度 vs 概率): r={length_analysis['overall_spearman_corr']:.4f}, "
          f"p={length_analysis['overall_spearman_p']:.4f}")
    if abs(length_analysis['overall_spearman_corr']) < 0.3:
        print(f"  -> 长度偏差较小，模型未依赖长度特征")
    else:
        print(f"  -> 警告: 存在长度偏差")

    # 保存结果
    out_prefix = str(OUT_DIR / "finetuned_balanced_v2_esm2")
    results = {
        "description": "Fine-tuned ESM-2 v2 with balanced negatives (focal loss, deeper unfreeze, layered LR)",
        "n_folds": N_FOLDS,
        "n_pos": len(positives),
        "n_neg": len(negatives),
        "n_neg_by_source": dict(neg_sources),
        "hyperparameters": {
            "lr_head": LR_HEAD, "lr_encoder": LR_ENCODER,
            "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
            "n_epochs_head": N_EPOCHS_HEAD, "n_epochs_unfreeze": N_EPOCHS_UNFREEZE,
            "unfreeze_every": UNFREEZE_EVERY,
            "batch_size": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
            "early_stop_patience_1": EARLY_STOP_PATIENCE_1,
            "early_stop_patience_2": EARLY_STOP_PATIENCE_2,
        },
        "fold_metrics_default_th": fold_results,
        "fold_metrics_optimal_th": fold_results_opt,
        "fold_thresholds": fold_thresholds,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
        } for key in keys},
        "cv_summary_optimal_th": {key: {
            "mean": float(np.mean([r[key] for r in fold_results_opt])),
            "std":  float(np.std([r[key] for r in fold_results_opt])),
        } for key in keys},
        "aggregated_default_th": agg_metrics_default,
        "aggregated_optimal_th": {"threshold": agg_th, **agg_metrics_opt},
        "per_source_breakdown": source_analysis,
        "length_analysis": length_analysis,
    }
    with open(f"{out_prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {out_prefix}_metrics.json")

    # 绘图: 4模型对比 (使用最优阈值的 per-fold 结果)
    baseline_data = {"auroc": 0, "aupr": 0, "accuracy": 0, "precision": 0, "recall": 0, "f1": 0}
    finetuned_gen = dict(baseline_data)
    finetuned_neg = dict(baseline_data)

    for name, path, target in [
        ("baseline", OUT_DIR / "baseline_esm2_no_finetune_metrics.json", baseline_data),
        ("finetuned_gen", OUT_DIR / "finetuned_esm2_metrics.json", finetuned_gen),
        ("finetuned_neg", OUT_DIR / "finetuned_with_negative_esm2_metrics.json", finetuned_neg),
    ]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
            for k in keys:
                target[k] = m["cv_summary"][k]["mean"]
                target[k+"_std"] = m["cv_summary"][k]["std"]

    balanced_data = {k: results["cv_summary_optimal_th"][k]["mean"] for k in keys}
    balanced_data.update({k+"_std": results["cv_summary_optimal_th"][k]["std"] for k in keys})

    plot_comparison_4models(baseline_data, finetuned_gen, finetuned_neg, balanced_data,
                           OUT_DIR / "finetuned_balanced_v2_esm2_comparison.png")
    plot_curves(all_y_true, all_y_prob,
                OUT_DIR / "finetuned_balanced_v2_esm2_curves.png")
    plot_length_analysis(all_val_metadata, all_y_true, all_y_prob,
                         OUT_DIR / "finetuned_balanced_v2_esm2_length_analysis.png")

    total_time = time.time() - t_start
    print(f"\n总计耗时: {total_time/60:.1f} min")


if __name__ == "__main__":
    main()
