#!/usr/bin/env python3
"""30-domain-adaptation.py — PepBDB 领域自适应 + HSA 评估。

三阶段实验:
  Phase A: 在全量 PepBDB 通用肽-受体结合数据 (~9604 对) 上做领域自适应微调
  Phase B-A: 冻结 DA encoder + LogisticRegression 评估 HSA 任务 (对标 Script 10)
  Phase B-B: 从 DA checkpoint 微调 HSA 任务 (对标 Script 19)
  Phase C: 4 模型对比 (Baseline / Script 19 / 30-A / 30-B)

输入:
  - hsa_data/dataset/pepbdb_clean.csv              (9604 通用结合对)
  - hsa_data/dataset/hsa_binding_peptides.csv      (171 HSA 正样本)
  - hsa_data/dataset/hsa_balanced_train.csv        (344 HSA 平衡数据)

输出:
  - models/esm2_650m_domain_adapted/               (Phase A checkpoint)
  - models/esm2_650m_da_hsa_finetuned/             (Phase B-B fold 权重)
  - eval_results/domain_adapted_30a_metrics.json
  - eval_results/domain_adapted_30b_metrics.json
  - eval_results/domain_adaptation_comparison.json
  - eval_results/domain_adaptation_comparison.png
  - eval_results/domain_adapted_30a_curves.png
  - eval_results/domain_adapted_30b_curves.png
  - eval_results/domain_adapted_30b_length_analysis.png
"""
import csv, json, math, os, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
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
BASE        = Path(".")
PEPBDB_FILE = BASE / "hsa_data/dataset/pepbdb_clean.csv"
HSA_POS_FILE = BASE / "hsa_data/dataset/hsa_binding_peptides.csv"
HSA_BAL_FILE = BASE / "hsa_data/dataset/hsa_balanced_train.csv"
MODEL_DIR   = BASE / "models" / "esm2_650m"
DA_CKPT_DIR = BASE / "models" / "esm2_650m_domain_adapted"
DA_FT_DIR   = BASE / "models" / "esm2_650m_da_hsa_finetuned"
OUT_DIR     = BASE / "eval_results"; OUT_DIR.mkdir(exist_ok=True)
MMSEQS_BIN  = r"C:\mmseqs\mmseqs.bat"

# 白蛋白排除 motifs
ALBUMIN_MOTIFS = ["RHPYFYAPELLFFAK", "LVRYTKKVPQVSTPTL", "CCKHPEAK"]

# ========== 随机种子 ==========
SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ========== 通用超参数 ==========
SEQ_MAX_LEN      = 1024
HIDDEN_DIM       = 1280
MICRO_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 8       # 有效 batch = 32
CLIP_GRAD        = 1.0
USE_AMP          = True
FOCAL_GAMMA      = 2.0
FOCAL_ALPHA      = 0.5

# ========== Phase A 超参数 (领域自适应) ==========
DA_LR_HEAD          = 5e-4
DA_LR_ENCODER       = 1e-5
DA_WEIGHT_DECAY     = 0.01
DA_WARMUP_RATIO     = 0.05
DA_N_EPOCHS_HEAD    = 5
DA_N_EPOCHS_UNFREEZE = 10
DA_UNFREEZE_EVERY   = 2
DA_PATIENCE_1       = 3
DA_PATIENCE_2       = 5
DA_VAL_RATIO        = 0.20

# ========== Phase B-B 超参数 (HSA 微调, 复用 Script 19) ==========
HSA_LR_HEAD          = 1e-3
HSA_LR_ENCODER       = 2e-5
HSA_WEIGHT_DECAY     = 0.01
HSA_WARMUP_RATIO     = 0.1
HSA_N_EPOCHS_HEAD    = 15
HSA_N_EPOCHS_UNFREEZE = 30
HSA_UNFREEZE_EVERY   = 3
HSA_PATIENCE_1       = 7
HSA_PATIENCE_2       = 10
N_FOLDS              = 5

# ========== Phase B-A 超参数 ==========
BATCH_SIZE_EMBED = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {DEVICE}")


# ========================================================================
# 1. 通用组件 (复用 Script 19 架构)
# ========================================================================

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


def reinit_head(model):
    """重新初始化分类头权重 (用于 Phase B-B)。"""
    hidden = model.esm.config.hidden_size
    model.head = nn.Sequential(
        nn.Linear(hidden * 2, hidden),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, 256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, 1),
    )
    return model


# ========================================================================
# 2. 训练工具
# ========================================================================

def focal_loss(logits, targets, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1 - targets) * (1 - probs)
    focal_weight = alpha * (1 - pt) ** gamma
    return (focal_weight * bce).mean()


def get_scheduler(optimizer, total_steps, warmup_steps):
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-7)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true, y_prob = np.array(y_true), np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc":     float(roc_auc_score(y_true, y_prob)),
        "aupr":      float(average_precision_score(y_true, y_prob)),
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
    }


def find_optimal_threshold(y_true, y_prob):
    best_f1, best_th = 0, 0.5
    for th in np.arange(0.2, 0.8, 0.01):
        preds = (y_prob >= th).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, th
    return best_th, best_f1


def make_param_groups(model, lr_head, lr_encoder):
    head_params = list(model.head.parameters())
    head_ids = set(id(p) for p in head_params)
    encoder_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head_params, "lr": lr_head}]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": lr_encoder})
    return groups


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

    return total_loss / max(n_samples, 1)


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


# ========================================================================
# 3. MMseqs2 聚类
# ========================================================================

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

    tsv_candidates = [clust / "clust_cluster.tsv", clust / "cluster.tsv"]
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


# ========================================================================
# 4. Phase A: PepBDB 领域自适应
# ========================================================================

def load_pepbdb_data():
    """加载 PepBDB 数据，排除白蛋白受体。"""
    rows = []
    n_albumin = 0
    with open(PEPBDB_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            receptor = r["receptor_seq"]
            if any(m in receptor for m in ALBUMIN_MOTIFS):
                n_albumin += 1
                continue
            rows.append({
                "pdb_id":       r["pdb_id"],
                "peptide_seq":  r["peptide_seq"],
                "receptor_seq": receptor,
                "peptide_len":  int(r["peptide_len"]),
                "receptor_len": int(r["receptor_len"]),
            })
    print(f"[PepBDB] 加载 {len(rows)} 对 (排除 {n_albumin} 条白蛋白)")
    return rows


def generate_shuffled_negatives(positives):
    """通过 derangement shuffle 生成负样本 (肽-受体随机错配)。"""
    n = len(positives)
    peptides = [p["peptide_seq"] for p in positives]
    receptors = [p["receptor_seq"] for p in positives]
    real_pairs = set(zip(peptides, receptors))

    # Derangement: 确保每个位置 shuffled[i] != i
    indices = list(range(n))
    shuffled = indices.copy()
    random.shuffle(shuffled)
    for i in range(n):
        if shuffled[i] == i:
            swap_with = (i + 1) % n
            shuffled[i], shuffled[swap_with] = shuffled[swap_with], shuffled[i]

    negatives = []
    used_pairs = set()

    for i in range(n):
        j = shuffled[i]
        receptor_j = receptors[j]
        # 跳过白蛋白受体
        if any(m in receptor_j for m in ALBUMIN_MOTIFS):
            continue
        pair = (peptides[i], receptor_j)
        if pair in real_pairs or pair in used_pairs:
            continue
        used_pairs.add(pair)
        negatives.append({
            "pdb_id":       f"neg_{positives[i]['pdb_id']}",
            "peptide_seq":  peptides[i],
            "receptor_seq": receptor_j,
            "peptide_len":  len(peptides[i]),
            "receptor_len": len(receptor_j),
            "label":        0,
        })

    # 补充不足的负样本 (如有跳过)
    if len(negatives) < n:
        needed = n - len(negatives)
        for _ in range(needed * 20):
            if len(negatives) >= n:
                break
            i = random.randint(0, n - 1)
            j = random.randint(0, n - 1)
            if i == j:
                continue
            pair = (peptides[i], receptors[j])
            if pair in real_pairs or pair in used_pairs:
                continue
            if any(m in receptors[j] for m in ALBUMIN_MOTIFS):
                continue
            used_pairs.add(pair)
            negatives.append({
                "pdb_id":       f"neg_rand_{i}_{j}",
                "peptide_seq":  peptides[i],
                "receptor_seq": receptors[j],
                "peptide_len":  len(peptides[i]),
                "receptor_len": len(receptors[j]),
                "label":        0,
            })

    print(f"[负样本] 生成 {len(negatives)} 条 (目标 {n})")
    return negatives


def build_da_dataset():
    """构建领域自适应数据集 (PepBDB 正样本 + 错配负样本)。"""
    pepbdb = load_pepbdb_data()

    for p in pepbdb:
        p["label"] = 1

    negatives = generate_shuffled_negatives(pepbdb)

    all_data = pepbdb + negatives
    random.shuffle(all_data)

    n_val = int(len(all_data) * DA_VAL_RATIO)
    val_data = all_data[:n_val]
    train_data = all_data[n_val:]

    n_pos_train = sum(1 for d in train_data if d["label"] == 1)
    n_neg_train = sum(1 for d in train_data if d["label"] == 0)
    n_pos_val = sum(1 for d in val_data if d["label"] == 1)
    n_neg_val = sum(1 for d in val_data if d["label"] == 0)

    print(f"\n[DA 数据集]")
    print(f"  总计: {len(all_data)} (正={len(pepbdb)}, 负={len(negatives)})")
    print(f"  Train: {len(train_data)} (正={n_pos_train}, 负={n_neg_train})")
    print(f"  Val:   {len(val_data)} (正={n_pos_val}, 负={n_neg_val})")

    return train_data, val_data


def train_domain_adaptation(train_data, val_data):
    """Phase A: 在 PepBDB 数据上训练领域自适应模型。"""
    DA_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = PairTokenizerSimple(MODEL_DIR)
    train_ds = BindingDataset(train_data, tokenizer)
    val_ds = BindingDataset(val_data, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    model = model.to(DEVICE)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.2f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc = 0.0
    no_improve = 0

    # ===== Phase A-1: 训练分类头 =====
    print(f"\n[Phase A-1] 训练分类头 ({DA_N_EPOCHS_HEAD} epochs, lr={DA_LR_HEAD})")
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=DA_LR_HEAD, weight_decay=DA_WEIGHT_DECAY)
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * DA_N_EPOCHS_HEAD
    warmup_steps = max(1, int(total_steps * DA_WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    for epoch in range(DA_N_EPOCHS_HEAD):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        elapsed = time.time() - t0
        print(f"  Epoch {epoch+1}/{DA_N_EPOCHS_HEAD}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({elapsed:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), DA_CKPT_DIR / "best_da.pt")
        else:
            no_improve += 1

        if no_improve >= DA_PATIENCE_1:
            print(f"  [早停] Phase A-1 epoch {epoch+1}")
            break

    # ===== Phase A-2: 逐步解冻 =====
    print(f"\n[Phase A-2] 逐步解冻 ({DA_N_EPOCHS_UNFREEZE} epochs)")
    n_encoder_layers = len(model.esm.encoder.layer)
    n_unfrozen = 1
    no_improve = 0

    model.unfreeze_last_k_layers(n_unfrozen)
    param_groups = make_param_groups(model, lr_head=DA_LR_HEAD * 0.1, lr_encoder=DA_LR_ENCODER)
    optimizer = AdamW(param_groups, weight_decay=DA_WEIGHT_DECAY)
    total_steps2 = len(train_loader) // GRAD_ACCUM_STEPS * DA_N_EPOCHS_UNFREEZE
    warmup2 = max(1, int(total_steps2 * DA_WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps2, warmup2)

    n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [解冻] 初始: {n_unfrozen} 层  可训练: {n_trainable_now/1e6:.2f}M")

    for epoch in range(DA_N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % DA_UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)

            lr_enc = DA_LR_ENCODER * (0.7 ** (n_unfrozen - 1))
            param_groups = make_param_groups(model, lr_head=DA_LR_HEAD * 0.1, lr_encoder=lr_enc)
            optimizer = AdamW(param_groups, weight_decay=DA_WEIGHT_DECAY)
            remaining = DA_N_EPOCHS_UNFREEZE - epoch
            steps_left = len(train_loader) // GRAD_ACCUM_STEPS * remaining
            warmup_left = max(1, int(steps_left * DA_WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, steps_left, warmup_left)

            n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  [解冻] epoch {epoch+1}: {n_unfrozen} 层  "
                  f"可训练: {n_trainable_now/1e6:.2f}M  lr_enc={lr_enc:.2e}")

        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        elapsed = time.time() - t0
        print(f"  Epoch {epoch+1}/{DA_N_EPOCHS_UNFREEZE}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({elapsed:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), DA_CKPT_DIR / "best_da.pt")
        else:
            no_improve += 1

        if no_improve >= DA_PATIENCE_2:
            print(f"  [早停] Phase A-2 epoch {epoch+1}")
            break

    # 加载最佳 checkpoint, 最终评估
    model.load_state_dict(torch.load(DA_CKPT_DIR / "best_da.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)
    print(f"\n[Phase A 最终] AUROC={final_metrics['auroc']:.4f}  "
          f"AUPR={final_metrics['aupr']:.4f}  F1={final_metrics['f1']:.4f}")

    # 保存元数据
    da_info = {
        "description": "Domain-adapted ESM-2 650M on PepBDB general binding data",
        "n_train": len(train_data),
        "n_val": len(val_data),
        "best_auroc": best_auroc,
        "final_val_metrics": final_metrics,
        "hyperparameters": {
            "lr_head": DA_LR_HEAD, "lr_encoder": DA_LR_ENCODER,
            "n_epochs_head": DA_N_EPOCHS_HEAD, "n_epochs_unfreeze": DA_N_EPOCHS_UNFREEZE,
            "unfreeze_every": DA_UNFREEZE_EVERY,
            "focal_gamma": FOCAL_GAMMA, "focal_alpha": FOCAL_ALPHA,
            "batch_size": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
        },
    }
    with open(DA_CKPT_DIR / "da_info.json", "w", encoding="utf-8") as f:
        json.dump(da_info, f, indent=2, ensure_ascii=False)

    del model
    torch.cuda.empty_cache()
    return best_auroc, final_metrics


# ========================================================================
# 5. Phase B-A: 冻结 DA encoder + LogReg (对标 Script 10)
# ========================================================================

def load_hsa_binding():
    """加载 HSA 结合正样本。"""
    rows = []
    with open(HSA_POS_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "receptor_seq": r["receptor_seq"],
                "peptide_seq":  r["peptide_seq"],
                "pdb_id":       r["pdb_id"],
                "source":       r.get("source", "unknown"),
            })
    return rows


def load_negative_candidates():
    """从 PepBDB 中加载非白蛋白肽序列作为负样本候选。"""
    candidates = []
    seen = set()
    try:
        with open(PEPBDB_FILE, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rec = r["receptor_seq"]
                if any(m in rec for m in ALBUMIN_MOTIFS):
                    continue
                pep = r["peptide_seq"]
                if pep and pep not in seen:
                    seen.add(pep)
                    candidates.append(pep)
    except FileNotFoundError:
        print("[!] pepbdb_clean.csv 不存在")
    return candidates


def generate_negatives_for_fold(pos_in_fold, neg_candidates, all_pos_seqs, n_neg):
    """为单个 fold 生成负样本。"""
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
                    })

    return negs


def extract_cls_embeddings(pairs, esm_model, hf_tokenizer, desc=""):
    """提取 CLS 嵌入 (与 Script 10 一致)。"""
    rec_seqs = [p["receptor_seq"] for p in pairs]
    pep_seqs = [p["peptide_seq"]  for p in pairs]
    sep = hf_tokenizer.pad_token
    combined = [f"{r}{sep}{pep}" for r, pep in zip(rec_seqs, pep_seqs)]

    n = len(combined)
    feats = []
    t0 = time.time()

    for i in range(0, n, BATCH_SIZE_EMBED):
        batch_texts = combined[i:i+BATCH_SIZE_EMBED]
        inputs = hf_tokenizer(
            batch_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=SEQ_MAX_LEN, add_special_tokens=True,
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = esm_model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]

        cls_vec = last_hidden[:, 0, :].cpu().numpy()
        feats.append(cls_vec)

        done = min(i + BATCH_SIZE_EMBED, n)
        if (i // BATCH_SIZE_EMBED + 1) % 20 == 0 or done == n:
            elapsed = time.time() - t0
            speed = done / elapsed if elapsed > 0 else 0
            print(f"    {desc}: {done}/{n}  {speed:.1f} seq/s")

    return np.concatenate(feats, axis=0)


def evaluate_30a():
    """Phase B-A: 冻结 DA encoder + LogReg 在 HSA 数据上评估。"""
    from transformers import AutoTokenizer

    # 加载 DA 模型 (仅 ESM 骨干)
    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    state = torch.load(DA_CKPT_DIR / "best_da.pt", weights_only=True)
    model.load_state_dict(state)
    model = model.to(DEVICE)
    model.eval()
    esm_backbone = model.esm
    hf_tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    # 加载 HSA 数据
    positives = load_hsa_binding()
    neg_candidates = load_negative_candidates()
    all_pos_seqs = set(p["peptide_seq"] for p in positives)
    print(f"[30-A] 正样本: {len(positives)}  负样本候选: {len(neg_candidates)}")

    # 聚类 + CV 划分
    pos_seqs = [p["peptide_seq"] for p in positives]
    cluster_labels = cluster_peptides(pos_seqs, min_id=0.40)
    print(f"[聚类] {len(set(cluster_labels))} 簇 / {len(positives)} 样本")

    for i, p in enumerate(positives):
        p["cluster"] = cluster_labels[i]

    cluster_counter = Counter(cluster_labels)
    min_cluster_size = min(cluster_counter.values())

    if min_cluster_size >= N_FOLDS:
        unique_clusters = sorted(set(cluster_labels))
        cluster_to_label = {c: i for i, c in enumerate(unique_clusters)}
        pseudo_y = np.array([cluster_to_label[p["cluster"]] for p in positives])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        use_stratify = True
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pseudo_y = None
        use_stratify = False

    fold_results = []
    all_y_true, all_y_prob = [], []
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    for fold_idx, (train_idx, test_idx) in enumerate(
            kf.split(positives, pseudo_y) if use_stratify else kf.split(positives), 1):
        print(f"\n  Fold {fold_idx}  train={len(train_idx)}  test={len(test_idx)}")

        pos_train = [positives[i] for i in train_idx]
        pos_test  = [positives[i] for i in test_idx]

        neg_train = generate_negatives_for_fold(pos_train, neg_candidates, all_pos_seqs, len(pos_train))
        neg_test  = generate_negatives_for_fold(pos_test,  neg_candidates, all_pos_seqs, len(pos_test))

        train_pairs = pos_train + neg_train
        test_pairs  = pos_test  + neg_test

        X_train = extract_cls_embeddings(train_pairs, esm_backbone, hf_tokenizer, f"fold{fold_idx} train")
        X_test  = extract_cls_embeddings(test_pairs,  esm_backbone, hf_tokenizer, f"fold{fold_idx} test")

        y_train = np.array([1]*len(pos_train) + [0]*len(neg_train))
        y_test  = np.array([1]*len(pos_test)  + [0]*len(neg_test))

        clf = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", random_state=SEED, n_jobs=-1,
        )
        clf.fit(X_train, y_train)

        test_prob = clf.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, test_prob)
        print(f"    AUROC={test_metrics['auroc']:.4f}  AUPR={test_metrics['aupr']:.4f}  "
              f"F1={test_metrics['f1']:.4f}")

        fold_results.append(test_metrics)
        all_y_true.extend(y_test.tolist())
        all_y_prob.extend(test_prob.tolist())

    del model
    torch.cuda.empty_cache()

    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    # 汇总
    print(f"\n[30-A 汇总]")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    agg_metrics = compute_metrics(all_y_true, all_y_prob)

    # 保存
    results_30a = {
        "description": "Domain-adapted ESM-2 (frozen) + LogReg on HSA data",
        "n_folds": N_FOLDS,
        "fold_metrics": fold_results,
        "cv_summary": {key: {
            "mean": float(np.mean([r[key] for r in fold_results])),
            "std":  float(np.std([r[key] for r in fold_results])),
        } for key in keys},
        "aggregated_metrics": agg_metrics,
    }
    with open(OUT_DIR / "domain_adapted_30a_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results_30a, f, indent=2, ensure_ascii=False)
    print(f"[保存] domain_adapted_30a_metrics.json")

    # ROC/PR 曲线
    plot_curves_simple(all_y_true, all_y_prob, "30-A: DA Encoder + LogReg",
                       OUT_DIR / "domain_adapted_30a_curves.png")

    return results_30a


# ========================================================================
# 6. Phase B-B: DA checkpoint + HSA 微调 (对标 Script 19)
# ========================================================================

def load_balanced_data():
    """加载 17 号脚本生成的平衡数据集。"""
    if not HSA_BAL_FILE.exists():
        print(f"[!] 未找到 {HSA_BAL_FILE}，请先运行 17-build-balanced-negatives.py")
        sys.exit(1)

    positives, negatives = [], []
    with open(HSA_BAL_FILE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "pdb_id":        r["pdb_id"],
                "peptide_chain": r.get("peptide_chain", "A"),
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


def finetune_one_fold_from_da(train_pairs, val_pairs, fold_idx, tokenizer, ckpt_dir):
    """从 DA checkpoint 微调单个 fold (对标 Script 19 的 finetune_one_fold)。"""
    print(f"\n{'='*50}")
    print(f"Fold {fold_idx}  train={len(train_pairs)}  val={len(val_pairs)}")

    n_pos_train = sum(1 for p in train_pairs if p["label"] == 1)
    n_neg_train = sum(1 for p in train_pairs if p["label"] == 0)
    n_pos_val   = sum(1 for p in val_pairs if p["label"] == 1)
    n_neg_val   = sum(1 for p in val_pairs if p["label"] == 0)
    print(f"  正/负: train={n_pos_train}/{n_neg_train}  val={n_pos_val}/{n_neg_val}")

    train_ds = BindingDataset(train_pairs, tokenizer)
    val_ds   = BindingDataset(val_pairs, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=MICRO_BATCH_SIZE * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # 加载 DA checkpoint, 重新初始化分类头
    model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
    da_state = torch.load(DA_CKPT_DIR / "best_da.pt", weights_only=True)

    # 只加载 ESM 骨干权重, 跳过分类头
    esm_state = {k: v for k, v in da_state.items() if k.startswith("esm.")}
    model.load_state_dict(esm_state, strict=False)
    print(f"  [DA] 加载 ESM 骨干权重 ({len(esm_state)} 个参数张量)")

    model = model.to(DEVICE)

    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {n_total/1e6:.1f}M  可训练: {n_trainable/1e6:.2f}M")

    scaler = GradScaler(enabled=USE_AMP)
    best_auroc, no_improve = 0.0, 0

    # ===== 阶段1: 训练分类头 =====
    print(f"\n  [阶段1] 训练分类头 ({HSA_N_EPOCHS_HEAD} epochs, lr={HSA_LR_HEAD})")
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=HSA_LR_HEAD, weight_decay=HSA_WEIGHT_DECAY)
    total_steps = len(train_loader) // GRAD_ACCUM_STEPS * HSA_N_EPOCHS_HEAD
    warmup_steps = max(1, int(total_steps * HSA_WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps, warmup_steps)

    for epoch in range(HSA_N_EPOCHS_HEAD):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{HSA_N_EPOCHS_HEAD}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= HSA_PATIENCE_1:
            print(f"    [早停] 阶段1 epoch {epoch+1}")
            break

    # ===== 阶段2: 逐步解冻 =====
    print(f"\n  [阶段2] 逐步解冻 ({HSA_N_EPOCHS_UNFREEZE} epochs)")
    n_encoder_layers = len(model.esm.encoder.layer)
    n_unfrozen = 1
    no_improve = 0

    model.unfreeze_last_k_layers(n_unfrozen)
    param_groups = make_param_groups(model, lr_head=HSA_LR_HEAD * 0.1, lr_encoder=HSA_LR_ENCODER)
    optimizer = AdamW(param_groups, weight_decay=HSA_WEIGHT_DECAY)
    total_steps2 = len(train_loader) // GRAD_ACCUM_STEPS * HSA_N_EPOCHS_UNFREEZE
    warmup2 = max(1, int(total_steps2 * HSA_WARMUP_RATIO))
    scheduler = get_scheduler(optimizer, total_steps2, warmup2)

    n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    [解冻] 初始: {n_unfrozen} 层  可训练: {n_trainable_now/1e6:.2f}M")

    for epoch in range(HSA_N_EPOCHS_UNFREEZE):
        if epoch > 0 and epoch % HSA_UNFREEZE_EVERY == 0:
            n_unfrozen = min(n_unfrozen + 1, n_encoder_layers)
            model.unfreeze_last_k_layers(n_unfrozen)

            lr_enc = HSA_LR_ENCODER * (0.7 ** (n_unfrozen - 1))
            param_groups = make_param_groups(model, lr_head=HSA_LR_HEAD * 0.1, lr_encoder=lr_enc)
            optimizer = AdamW(param_groups, weight_decay=HSA_WEIGHT_DECAY)
            remaining = HSA_N_EPOCHS_UNFREEZE - epoch
            steps_left = len(train_loader) // GRAD_ACCUM_STEPS * remaining
            warmup_left = max(1, int(steps_left * HSA_WARMUP_RATIO))
            scheduler = get_scheduler(optimizer, steps_left, warmup_left)

            n_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"    [解冻] epoch {epoch+1}: {n_unfrozen} 层  "
                  f"可训练: {n_trainable_now/1e6:.2f}M  lr_enc={lr_enc:.2e}")

        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer, scheduler, scaler,
                           DEVICE, GRAD_ACCUM_STEPS, CLIP_GRAD)
        y_true, y_prob = eval_model(model, val_loader, DEVICE)
        metrics = compute_metrics(y_true, y_prob)
        print(f"    Epoch {epoch+1}/{HSA_N_EPOCHS_UNFREEZE}  loss={loss:.4f}  "
              f"AUROC={metrics['auroc']:.4f}  AUPR={metrics['aupr']:.4f}  "
              f"F1={metrics['f1']:.4f}  ({time.time()-t0:.0f}s)")

        if metrics["auroc"] > best_auroc:
            best_auroc = metrics["auroc"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_dir / f"fold{fold_idx}_best.pt")
        else:
            no_improve += 1

        if no_improve >= HSA_PATIENCE_2:
            print(f"    [早停] 阶段2 epoch {epoch+1}")
            break

    # 加载最佳, 最终评估
    model.load_state_dict(torch.load(ckpt_dir / f"fold{fold_idx}_best.pt", weights_only=True))
    y_true, y_prob = eval_model(model, val_loader, DEVICE)
    final_metrics = compute_metrics(y_true, y_prob)

    opt_th, opt_f1 = find_optimal_threshold(y_true, y_prob)
    final_metrics_opt = compute_metrics(y_true, y_prob, threshold=opt_th)
    print(f"  [最佳] AUROC={final_metrics['auroc']:.4f}  AUPR={final_metrics['aupr']:.4f}")
    print(f"  [最优阈值] th={opt_th:.2f}  F1={opt_f1:.4f}")

    del model
    torch.cuda.empty_cache()
    return final_metrics, final_metrics_opt, opt_th, y_true, y_prob


def evaluate_30b():
    """Phase B-B: 从 DA checkpoint 微调 HSA 数据。"""
    DA_FT_DIR.mkdir(parents=True, exist_ok=True)

    positives, negatives = load_balanced_data()
    print(f"[30-B] 正样本: {len(positives)}  负样本: {len(negatives)}")

    random.shuffle(negatives)

    # 聚类
    pos_seqs = [p["peptide_seq"] for p in positives]
    pos_clusters = cluster_peptides(pos_seqs, min_id=0.40)
    print(f"[聚类] {len(set(pos_clusters))} 簇 / {len(positives)} 样本")

    for i, p in enumerate(positives):
        p["cluster"] = pos_clusters[i]

    cluster_counter = Counter(pos_clusters)
    min_cluster_size = min(cluster_counter.values())

    if min_cluster_size >= N_FOLDS:
        unique_clusters = sorted(set(pos_clusters))
        cluster_to_label = {c: i for i, c in enumerate(unique_clusters)}
        pseudo_y = np.array([cluster_to_label[p["cluster"]] for p in positives])
        kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        use_stratify = True
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        pseudo_y = None
        use_stratify = False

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

        n_neg = len(negatives)
        neg_per_fold = n_neg // N_FOLDS
        neg_start = (fold_idx - 1) * neg_per_fold
        neg_end = neg_start + neg_per_fold if fold_idx < N_FOLDS else n_neg

        neg_train = negatives[:neg_start] + negatives[neg_end:]
        neg_val   = negatives[neg_start:neg_end]

        train_pairs = pos_train + neg_train
        val_pairs   = pos_val + neg_val

        metrics, metrics_opt, opt_th, y_true, y_prob = finetune_one_fold_from_da(
            train_pairs, val_pairs, fold_idx, tokenizer, DA_FT_DIR
        )
        fold_results.append(metrics)
        fold_results_opt.append(metrics_opt)
        fold_thresholds.append(opt_th)
        all_y_true.extend(y_true.tolist())
        all_y_prob.extend(y_prob.tolist())
        all_val_metadata.extend(val_pairs)

    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    # 汇总
    print(f"\n{'='*50}")
    print("=== 30-B 5-Fold CV 汇总 ===")
    print("\n[默认阈值 0.5]")
    for key in keys:
        vals = [r[key] for r in fold_results]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    print(f"\n[最优阈值 (per-fold)]")
    print(f"  阈值: {[f'{t:.2f}' for t in fold_thresholds]}")
    for key in keys:
        vals = [r[key] for r in fold_results_opt]
        print(f"  {key:12s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    agg_th, agg_f1 = find_optimal_threshold(all_y_true, all_y_prob)
    agg_metrics_default = compute_metrics(all_y_true, all_y_prob, threshold=0.5)
    agg_metrics_opt = compute_metrics(all_y_true, all_y_prob, threshold=agg_th)

    # 长度偏差分析
    length_analysis = analyze_length_bias(all_val_metadata, all_y_true, all_y_prob)
    print(f"\n[长度偏差] Spearman r={length_analysis['overall_spearman_corr']:.4f}, "
          f"p={length_analysis['overall_spearman_p']:.4f}")

    # 按来源分析
    source_analysis = analyze_per_source(all_val_metadata, all_y_true, all_y_prob, threshold=agg_th)

    # 保存
    results_30b = {
        "description": "Domain-adapted ESM-2 + HSA fine-tune (from DA checkpoint)",
        "n_folds": N_FOLDS,
        "n_pos": len(positives),
        "n_neg": len(negatives),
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
    with open(OUT_DIR / "domain_adapted_30b_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results_30b, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] domain_adapted_30b_metrics.json")

    # 绘图
    plot_curves_simple(all_y_true, all_y_prob, "30-B: DA + HSA Fine-tune",
                       OUT_DIR / "domain_adapted_30b_curves.png")
    plot_length_analysis(all_val_metadata, all_y_true, all_y_prob,
                         OUT_DIR / "domain_adapted_30b_length_analysis.png")

    return results_30b


# ========================================================================
# 7. 诊断分析
# ========================================================================

def analyze_per_source(val_metadata, y_true, y_prob, threshold=0.5):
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
        results[key] = {
            "n": len(yt),
            "mean_prob": float(np.mean(yp)),
            "std_prob": float(np.std(yp)),
        }
        if key == "positive":
            results[key]["recall"] = float(np.mean(yhat == 1))
        else:
            results[key]["specificity"] = float(np.mean(yhat == 0))

    return results


def analyze_length_bias(val_metadata, y_true, y_prob):
    lengths = np.array([m["peptide_len"] for m in val_metadata])
    y_prob = np.array(y_prob)
    y_true = np.array(y_true)

    corr, p_val = spearmanr(lengths, y_prob)

    results = {
        "overall_spearman_corr": float(corr),
        "overall_spearman_p": float(p_val),
    }

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    if pos_mask.sum() > 2:
        c_pos, p_pos = spearmanr(lengths[pos_mask], y_prob[pos_mask])
        results["pos_spearman_corr"] = float(c_pos)
        results["pos_spearman_p"] = float(p_pos)
    if neg_mask.sum() > 2:
        c_neg, p_neg = spearmanr(lengths[neg_mask], y_prob[neg_mask])
        results["neg_spearman_corr"] = float(c_neg)
        results["neg_spearman_p"] = float(p_neg)

    return results


# ========================================================================
# 8. 绘图
# ========================================================================

def plot_curves_simple(y_true, y_prob, title_prefix, out_path):
    """ROC + PR 曲线。"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    aupr  = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, lw=2, label=f"AUROC={auroc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title(f"{title_prefix} — ROC"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(rec, prec, lw=2, label=f"AUPR={aupr:.3f}")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", lw=1, label="Random")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{title_prefix} — PR"); axes[1].legend(); axes[1].grid(alpha=0.3)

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
    axes[0].legend(); axes[0].grid(alpha=0.3)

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
    axes[2].legend(); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Length Bias Analysis (30-B: DA + HSA Fine-tune)", fontsize=14, y=1.02)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


def plot_comparison(baseline, script19, result_30a, result_30b, out_path):
    """4 模型对比图。"""
    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]
    labels = [
        "Baseline\n(frozen ESM-2\n+ LogReg)",
        "Script 19\n(direct HSA\nfine-tune)",
        "30-A\n(DA encoder\n+ LogReg)",
        "30-B\n(DA + HSA\nfine-tune)",
    ]
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    x = np.arange(len(keys))
    width = 0.20

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, (data, label, color) in enumerate(zip(
            [baseline, script19, result_30a, result_30b], labels, colors)):
        vals = [data.get(k, 0) for k in keys]
        errs = [data.get(k+"_std", 0) for k in keys]
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width, yerr=errs, label=label, color=color, alpha=0.8, capsize=3)
        for j, (v, e) in enumerate(zip(vals, errs)):
            ax.text(j + offset, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=6, rotation=45)

    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([k.upper() for k in keys])
    ax.set_title("ESM-2 HSA Binding: 4-Model Comparison (Baseline / Script 19 / 30-A / 30-B)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.3, 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[保存] {out_path}")


# ========================================================================
# 9. 主流程
# ========================================================================

def main():
    t_start = time.time()

    # ===== Phase A: 领域自适应 =====
    print("=" * 60)
    print("Phase A: PepBDB 领域自适应")
    print("=" * 60)

    train_data, val_data = build_da_dataset()
    da_auroc, da_metrics = train_domain_adaptation(train_data, val_data)

    # ===== Phase B-A: DA encoder + LogReg =====
    print(f"\n{'='*60}")
    print("Phase B-A: DA Encoder + LogReg on HSA")
    print("=" * 60)

    results_30a = evaluate_30a()

    # ===== Phase B-B: DA + HSA 微调 =====
    print(f"\n{'='*60}")
    print("Phase B-B: DA + HSA Fine-tune")
    print("=" * 60)

    results_30b = evaluate_30b()

    # ===== Phase C: 4 模型对比 =====
    print(f"\n{'='*60}")
    print("Phase C: 4-Model Comparison")
    print("=" * 60)

    keys = ["auroc", "aupr", "accuracy", "precision", "recall", "f1"]

    # 加载历史结果
    baseline_data = {k: 0 for k in keys}
    script19_data = {k: 0 for k in keys}

    for name, path, target in [
        ("baseline", OUT_DIR / "baseline_esm2_no_finetune_metrics.json", baseline_data),
        ("script19", OUT_DIR / "finetuned_balanced_v2_esm2_metrics.json", script19_data),
    ]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
            for k in keys:
                target[k] = m["cv_summary"][k]["mean"]
                target[k+"_std"] = m["cv_summary"][k]["std"]
            print(f"  [加载] {name}: AUROC={target['auroc']:.4f}")
        else:
            print(f"  [!] 未找到 {path}")

    # 构建 30-A 和 30-B 数据
    data_30a = {}
    for k in keys:
        data_30a[k] = results_30a["cv_summary"][k]["mean"]
        data_30a[k+"_std"] = results_30a["cv_summary"][k]["std"]

    # 30-B 使用最优阈值结果
    data_30b = {}
    for k in keys:
        data_30b[k] = results_30b["cv_summary_optimal_th"][k]["mean"]
        data_30b[k+"_std"] = results_30b["cv_summary_optimal_th"][k]["std"]

    # 打印对比
    print(f"\n{'='*50}")
    print("=== 4-Model Comparison ===")
    print(f"  {'Metric':>12s}  {'Baseline':>10s}  {'Script19':>10s}  {'30-A':>10s}  {'30-B':>10s}")
    for k in keys:
        print(f"  {k:>12s}  {baseline_data.get(k,0):>10.4f}  {script19_data.get(k,0):>10.4f}  "
              f"{data_30a.get(k,0):>10.4f}  {data_30b.get(k,0):>10.4f}")

    # 保存对比 JSON
    comparison = {
        "baseline": baseline_data,
        "script19": script19_data,
        "30a_da_logreg": data_30a,
        "30b_da_finetune": data_30b,
        "domain_adaptation_val_metrics": da_metrics,
    }
    with open(OUT_DIR / "domain_adaptation_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] domain_adaptation_comparison.json")

    # 对比图
    plot_comparison(baseline_data, script19_data, data_30a, data_30b,
                    OUT_DIR / "domain_adaptation_comparison.png")

    total_time = time.time() - t_start
    print(f"\n总计耗时: {total_time/60:.1f} min")
    print(f"\n[完成] 所有阶段完成！")


if __name__ == "__main__":
    main()
