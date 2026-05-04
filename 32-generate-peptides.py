#!/usr/bin/env python3
"""32-generate-peptides.py — 基于30-B模型生成HSA结合肽候选。

策略:
  1. 随机生成初始肽库（长度10-30aa，遵循正样本长度分布）
  2. 基于已知正样本生成变体（单点突变、截断、延伸）
  3. 使用30-B 5-fold模型ensemble打分筛选
  4. 对高分候选进行MCMC局部优化

输入:
  - models/esm2_650m_da_hsa_finetuned/fold{1-5}_best.pt (30-B权重)
  - hsa_data/dataset/hsa_balanced_train.csv (参考正样本)

输出:
  - generated_peptides/candidates_lv{1-3}.csv (分层候选)
  - generated_peptides/optimization_log.json
"""
import csv, json, math, os, random, sys, time
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from scipy.stats import spearmanr

# ========== 路径配置 ==========
BASE = Path(".")
MODEL_DIR = BASE / "models" / "esm2_650m"
DA_FINETUNE_DIR = BASE / "models" / "esm2_650m_da_hsa_finetuned"
TRAIN_DATA = BASE / "hsa_data/dataset/hsa_balanced_train.csv"
OUT_DIR = BASE / "generated_peptides"; OUT_DIR.mkdir(exist_ok=True)

# HSA受体序列（使用最长结构4K2C: 585 aa作为模板）
# 实际使用时会用ESM-2处理整个序列，这里仅作配对使用
HSA_RECEPTOR_SEQ = """DAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKTCVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFHDNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQKFGERAFKAWAVARLSQRFPKAEFAEVSKLVTDLTKVHTECCHGDLLECADDRADLAKYICENQDSISSKLKECCEKPLLEKSHCIAEVENDEMPADLPSLAADFVESKDVCKNYAEAKDVFLGMFLYEYARRHPDYSVVLLLRLAKTYETTLEKCCAAADPHECYAKVFDEFKPLVEEPQNLIKQNCELFEQLGEYKFQNALLVRYTKKVPQVSTPTLVEVSRNLGKVGSKCCKHPEAKRMPCAEDYLSVVLNQLCVLHEKTPVSDRVTKCCTESLVNRRPCFSALTPDETYVPKAFDEKLFTFHADICTLPDTEKQIKKQTALVELVKHKPKATKEQLKAVMDDFAAFVEKCCKADDKETCFAEEGKKLVAASQAALGL"""  # 585 aa

# ========== 超参数 ==========
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 生成参数
GEN_CONFIG = {
    "n_random_init": 5000,      # 随机生成初始数量 (增加5倍)
    "n_variants_per_positive": 30,  # 每个正样本生成变体数 (减少以避免专利重复)
    "length_range": (10, 35),     # 肽长度范围
    "mutation_rate": 0.25,        # 单点突变率 (增加变异度)
    "n_mcmc_iterations": 100,     # MCMC优化步数
    "temperature": 0.5,           # MCMC接受温度
    "top_k_selection": 200,       # 每层保留候选数
    "use_only_non_patent_sources": True,  # 仅使用非专利来源(literature_paper)
    "use_patent_variants": False,  # 禁用专利序列变体生成
}

# 氨基酸频率（正样本统计用于偏置采样）
AA_FREQ = {
    'A': 0.089, 'R': 0.056, 'N': 0.039, 'D': 0.047, 'C': 0.013,
    'E': 0.070, 'Q': 0.038, 'G': 0.073, 'H': 0.023, 'I': 0.055,
    'L': 0.096, 'K': 0.076, 'M': 0.019, 'F': 0.038, 'P': 0.046,
    'S': 0.069, 'T': 0.055, 'W': 0.012, 'Y': 0.030, 'V': 0.066,
}
AAs = list(AA_FREQ.keys())
AA_WEIGHTS = list(AA_FREQ.values())


# =======================================================================
# 1. 数据加载与模型
# =======================================================================

class PairTokenizerSimple:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.pad_token = self.tokenizer.pad_token or "<pad>"

    def encode(self, receptor_seq, peptide_seq, max_len=1024):
        combined = f"{receptor_seq}{self.pad_token}{peptide_seq}"
        enc = self.tokenizer(
            combined, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_len, add_special_tokens=True,
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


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

    def forward(self, input_ids, attention_mask):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last_hidden = out.hidden_states[-1]
        cls_vec = last_hidden[:, 0, :]
        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_vec = (last_hidden * mask_expanded).sum(1) / mask_expanded.sum(1).clamp(min=1)
        combined = torch.cat([cls_vec, mean_vec], dim=-1)
        logits = self.head(combined).squeeze(-1)
        return logits


def load_positive_peptides():
    """加载训练集正样本作为种子。

    如果 use_only_non_patent_sources=True，则只加载非专利来源(literature_paper*)。
    """
    peptides = []
    with open(TRAIN_DATA, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["label"]) == 1:
                source = r.get("source", "unknown")
                # 过滤专利来源序列
                if GEN_CONFIG["use_only_non_patent_sources"] and "patent" in source.lower():
                    continue
                peptides.append({
                    "seq": r["peptide_seq"],
                    "len": int(r["peptide_len"]),
                    "source": source,
                })
    return peptides


def load_ensemble_models(tokenizer):
    """加载5-fold模型权重用于ensemble。"""
    models = []
    for fold_idx in range(1, 6):
        ckpt_path = DA_FINETUNE_DIR / f"fold{fold_idx}_best.pt"
        if not ckpt_path.exists():
            print(f"[!] 未找到 {ckpt_path}")
            continue

        model = ESM2BindingClassifier(MODEL_DIR, freeze_encoder=True)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        model = model.to(DEVICE)
        model.eval()
        models.append((fold_idx, model))
        print(f"[加载] Fold {fold_idx}")

    if not models:
        raise RuntimeError("未找到任何fold权重，请先运行30-domain-adaptation.py")

    return models, tokenizer


# =======================================================================
# 2. 肽生成策略
# =======================================================================

def generate_random_peptide(length: int) -> str:
    """根据氨基酸频率随机生成序列。"""
    return "".join(random.choices(AAs, weights=AA_WEIGHTS, k=length))


def generate_length_distribution(peptides: List[Dict]) -> List[int]:
    """基于正样本长度分布采样。"""
    lengths = [p["len"] for p in peptides]
    return lengths


def mutate_sequence(seq: str, n_positions: int = 1) -> str:
    """单点或多点突变。"""
    seq_list = list(seq)
    positions = random.sample(range(len(seq)), min(n_positions, len(seq)))
    for pos in positions:
        # 突变为不同氨基酸
        original = seq_list[pos]
        choices = [aa for aa in AAs if aa != original]
        weights = [AA_FREQ[aa] for aa in choices]
        total = sum(weights)
        weights = [w/total for w in weights]
        seq_list[pos] = random.choices(choices, weights=weights, k=1)[0]
    return "".join(seq_list)


def truncate_sequence(seq: str, min_len: int = 10) -> str:
    """随机截断N端或C端。"""
    if len(seq) <= min_len:
        return seq
    # 随机截断一端
    if random.random() < 0.5:
        # N端截断
        cut = random.randint(0, len(seq) - min_len)
        return seq[cut:]
    else:
        # C端截断
        cut = random.randint(min_len, len(seq))
        return seq[:cut]


def extend_sequence(seq: str, max_len: int = 35) -> str:
    """随机延伸N端或C端。"""
    if len(seq) >= max_len:
        return seq
    to_add = random.randint(1, max_len - len(seq))
    extension = generate_random_peptide(to_add)
    if random.random() < 0.5:
        return extension + seq
    else:
        return seq + extension


def generate_from_template(template: str, n_variants: int) -> List[str]:
    """基于模板生成变体。"""
    variants = set([template])  # 包含原始序列

    for _ in range(n_variants):
        op = random.choice(["mutate", "truncate", "extend", "combo"])
        seq = template

        if op == "mutate":
            n_mut = random.randint(1, max(1, len(seq) // 5))
            seq = mutate_sequence(seq, n_mut)
        elif op == "truncate":
            seq = truncate_sequence(seq)
        elif op == "extend":
            seq = extend_sequence(seq)
        elif op == "combo":
            # 突变+截断/延伸
            seq = mutate_sequence(seq, random.randint(1, 2))
            if random.random() < 0.5:
                seq = truncate_sequence(seq)
            else:
                seq = extend_sequence(seq)

        if 10 <= len(seq) <= 35:
            variants.add(seq)

    return list(variants)


def generate_initial_library(positive_peptides: List[Dict]) -> List[Dict]:
    """生成初始候选库。"""
    candidates = []
    seen = set()

    # 1. 随机生成
    length_pool = generate_length_distribution(positive_peptides)
    print(f"\n[生成1] 随机生成 {GEN_CONFIG['n_random_init']} 条序列...")
    for i in range(GEN_CONFIG['n_random_init']):
        length = random.choice(length_pool)
        seq = generate_random_peptide(length)
        if seq not in seen:
            seen.add(seq)
            candidates.append({
                "seq": seq,
                "len": len(seq),
                "source": "random",
                "generation_step": 0,
            })

    # 2. 基于正样本变体（仅非专利来源）
    if GEN_CONFIG["use_patent_variants"] or len(positive_peptides) > 0:
        source_type = "非专利来源" if GEN_CONFIG["use_only_non_patent_sources"] else "全部来源"
        print(f"[生成2] 基于 {len(positive_peptides)} 个{source_type}正样本生成变体...")
        for pos_pep in positive_peptides:
            variants = generate_from_template(
                pos_pep["seq"],
                GEN_CONFIG['n_variants_per_positive']
            )
            for seq in variants:
                if seq not in seen and 10 <= len(seq) <= 35:
                    seen.add(seq)
                    candidates.append({
                        "seq": seq,
                        "len": len(seq),
                        "source": f"variant_of_{pos_pep['source']}",
                        "template": pos_pep["seq"],
                        "generation_step": 0,
                    })

    print(f"[初始库] 总计 {len(candidates)} 条唯一序列")
    return candidates


# =======================================================================
# 3. Ensemble评估
# =======================================================================

def score_peptides_batch(candidates: List[Dict], models: List[Tuple[int, ESM2BindingClassifier]],
                         tokenizer, batch_size: int = 32) -> List[Dict]:
    """使用ensemble模型批量打分。"""

    def evaluate_batch(sequences):
        """评估一批序列，返回ensemble平均概率。"""
        batch_probs = []

        for fold_idx, model in models:
            probs = []
            for seq in sequences:
                ids, mask = tokenizer.encode(HSA_RECEPTOR_SEQ, seq)
                ids = ids.unsqueeze(0).to(DEVICE)
                mask = mask.unsqueeze(0).to(DEVICE)

                with torch.no_grad(), autocast(enabled=True, dtype=torch.float16):
                    logits = model(ids, mask)
                    prob = torch.sigmoid(logits).item()
                probs.append(prob)
            batch_probs.append(probs)

        # ensemble平均
        ensemble_probs = np.mean(batch_probs, axis=0).tolist()
        fold_stds = np.std(batch_probs, axis=0).tolist()

        return ensemble_probs, fold_stds

    # 分批处理
    results = []
    n_batches = math.ceil(len(candidates) / batch_size)

    for i in range(n_batches):
        batch = candidates[i * batch_size:(i + 1) * batch_size]
        sequences = [c["seq"] for c in batch]

        probs, fold_stds = evaluate_batch(sequences)

        for j, candidate in enumerate(batch):
            results.append({
                **candidate,
                "prob": probs[j],
                "fold_std": fold_stds[j],  # fold间标准差，衡量模型置信度
                "fold_probs": [bp[j] for bp in batch_probs] if 'batch_probs' in dir() else [],
            })

        if (i + 1) % 10 == 0:
            print(f"  评估进度: {i+1}/{n_batches}")

    return results


# =======================================================================
# 4. MCMC局部优化
# =======================================================================

def mcmc_optimize(candidates: List[Dict], models, tokenizer,
                  n_iterations: int = 100, temperature: float = 0.5) -> List[Dict]:
    """对高分候选进行MCMC优化。"""

    # 选择前20%进行优化
    n_optimize = max(10, len(candidates) // 5)
    seeds = sorted(candidates, key=lambda x: x["prob"], reverse=True)[:n_optimize]

    print(f"\n[MCMC优化] 对 top-{n_optimize} 候选进行 {n_iterations} 步优化...")

    optimized = []
    all_visited = set(c["seq"] for c in candidates)

    for seed in seeds:
        current_seq = seed["seq"]
        current_prob = seed["prob"]
        best_seq, best_prob = current_seq, current_prob

        history = [(0, current_seq, current_prob)]

        for step in range(n_iterations):
            # 生成邻居：单点突变
            neighbor = mutate_sequence(current_seq, n_positions=1)

            if neighbor in all_visited:
                continue
            all_visited.add(neighbor)

            # 评估邻居
            ids, mask = tokenizer.encode(HSA_RECEPTOR_SEQ, neighbor)
            ids = ids.unsqueeze(0).to(DEVICE)
            mask = mask.unsqueeze(0).to(DEVICE)

            fold_probs = []
            for fold_idx, model in models:
                with torch.no_grad(), autocast(enabled=True, dtype=torch.float16):
                    logits = model(ids, mask)
                    prob = torch.sigmoid(logits).item()
                fold_probs.append(prob)

            neighbor_prob = np.mean(fold_probs)

            # Metropolis接受准则
            delta = neighbor_prob - current_prob
            if delta > 0 or random.random() < math.exp(delta / temperature):
                current_seq = neighbor
                current_prob = neighbor_prob

            if neighbor_prob > best_prob:
                best_seq, best_prob = neighbor, neighbor_prob

            history.append((step + 1, current_seq, current_prob))

        optimized.append({
            "seq": best_seq,
            "len": len(best_seq),
            "prob": best_prob,
            "source": f"mcmc_optimized_from_{seed['source']}",
            "original_seq": seed["seq"],
            "original_prob": seed["prob"],
            "improvement": best_prob - seed["prob"],
            "generation_step": "mcmc",
        })

        print(f"  MCMC: {seed['seq'][:20]}... ({seed['prob']:.3f}) -> {best_seq[:20]}... ({best_prob:.3f})")

    return optimized


# =======================================================================
# 5. 多样性过滤
# =======================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    """计算编辑距离。"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def deduplicate_by_similarity(candidates: List[Dict],
                              min_distance: int = 3,
                              top_k: int = 200) -> List[Dict]:
    """基于序列相似度去重，保留高分多样候选。"""
    sorted_candidates = sorted(candidates, key=lambda x: x["prob"], reverse=True)

    selected = []
    for cand in sorted_candidates:
        if len(selected) >= top_k:
            break

        # 检查与已选候选的距离
        is_diverse = True
        for sel in selected:
            dist = levenshtein_distance(cand["seq"], sel["seq"])
            if dist < min_distance:
                is_diverse = False
                break

        if is_diverse:
            selected.append(cand)

    return selected


# =======================================================================
# 6. 主流程
# =======================================================================

def main():
    t_start = time.time()

    print("=" * 60)
    print("HSA结合肽生成 (基于30-B DA+Fine-tune模型)")
    print("=" * 60)

    # 打印配置信息
    print(f"\n[配置]")
    print(f"  随机生成数量: {GEN_CONFIG['n_random_init']}")
    print(f"  变体生成: {'禁用' if not GEN_CONFIG['use_patent_variants'] and GEN_CONFIG['use_only_non_patent_sources'] else '启用'}")
    print(f"  仅使用非专利来源: {GEN_CONFIG['use_only_non_patent_sources']}")
    print(f"  突变率: {GEN_CONFIG['mutation_rate']}")
    print(f"  MCMC优化步数: {GEN_CONFIG['n_mcmc_iterations']}")

    # 加载数据
    print("\n[1/6] 加载正样本参考...")
    positive_peptides = load_positive_peptides()
    print(f"  正样本数: {len(positive_peptides)}")
    print(f"  长度分布: min={min(p['len'] for p in positive_peptides)}, "
          f"max={max(p['len'] for p in positive_peptides)}, "
          f"mean={sum(p['len'] for p in positive_peptides)/len(positive_peptides):.1f}")

    # 加载模型
    print("\n[2/6] 加载30-B Ensemble模型...")
    tokenizer = PairTokenizerSimple(MODEL_DIR)
    models, tokenizer = load_ensemble_models(tokenizer)
    print(f"  加载模型数: {len(models)}")

    # 生成初始库
    print("\n[3/6] 生成初始候选库...")
    candidates = generate_initial_library(positive_peptides)

    # 评估筛选Level 1
    print("\n[4/6] Level 1: Ensemble评估...")
    scored = score_peptides_batch(candidates, models, tokenizer, batch_size=16)

    # 分层筛选
    lv1_candidates = sorted(scored, key=lambda x: x["prob"], reverse=True)[:GEN_CONFIG["top_k_selection"]]
    print(f"  Level 1 (Top {GEN_CONFIG['top_k_selection']}): 概率范围 [{lv1_candidates[-1]['prob']:.3f}, {lv1_candidates[0]['prob']:.3f}]")

    # MCMC优化 Level 2
    print("\n[5/6] Level 2: MCMC局部优化...")
    optimized = mcmc_optimize(lv1_candidates, models, tokenizer,
                             n_iterations=GEN_CONFIG["n_mcmc_iterations"],
                             temperature=GEN_CONFIG["temperature"])

    # 合并并筛选Level 2
    combined = lv1_candidates + optimized
    lv2_candidates = deduplicate_by_similarity(combined, min_distance=3, top_k=GEN_CONFIG["top_k_selection"])
    print(f"  Level 2 (优化+去重后): {len(lv2_candidates)} 条")

    # 最终精筛 Level 3
    print("\n[6/6] Level 3: 高置信度精筛...")
    # 选择 fold_std 低（模型一致性好）且概率高的
    lv3_candidates = sorted(
        [c for c in lv2_candidates if c.get("fold_std", 0) < 0.15],
        key=lambda x: x["prob"],
        reverse=True
    )[:100]

    if len(lv3_candidates) < 50:
        # 如果条件太严，放松标准
        lv3_candidates = lv2_candidates[:100]

    print(f"  Level 3 (高置信度): {len(lv3_candidates)} 条")

    # 保存结果
    print("\n[保存结果]")

    # Level 1: 全面探索候选
    with open(OUT_DIR / "candidates_lv1_exploratory.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seq", "len", "prob", "fold_std", "source", "generation_step"])
        writer.writeheader()
        for c in lv1_candidates:
            writer.writerow({
                "seq": c["seq"],
                "len": c["len"],
                "prob": f"{c['prob']:.4f}",
                "fold_std": f"{c.get('fold_std', 0):.4f}",
                "source": c.get("source", ""),
                "generation_step": c.get("generation_step", ""),
            })
    print(f"  - {OUT_DIR / 'candidates_lv1_exploratory.csv'}")

    # Level 2: 优化后候选
    with open(OUT_DIR / "candidates_lv2_optimized.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seq", "len", "prob", "fold_std", "source",
                                                "original_seq", "original_prob", "improvement"])
        writer.writeheader()
        for c in lv2_candidates:
            row = {
                "seq": c["seq"],
                "len": c["len"],
                "prob": f"{c['prob']:.4f}",
                "fold_std": f"{c.get('fold_std', 0):.4f}",
                "source": c.get("source", ""),
            }
            if "original_seq" in c:
                row.update({
                    "original_seq": c["original_seq"],
                    "original_prob": f"{c['original_prob']:.4f}",
                    "improvement": f"{c['improvement']:.4f}",
                })
            writer.writerow(row)
    print(f"  - {OUT_DIR / 'candidates_lv2_optimized.csv'}")

    # Level 3: 高置信度推荐
    with open(OUT_DIR / "candidates_lv3_recommended.json", "w", encoding="utf-8") as f:
        json.dump({
            "description": "基于30-B模型的高置信度HSA结合肽候选",
            "n_models": len(models),
            "generation_config": GEN_CONFIG,
            "candidates": [
                {
                    "rank": i + 1,
                    "sequence": c["seq"],
                    "length": c["len"],
                    "binding_probability": round(c["prob"], 4),
                    "model_agreement": round(1 - c.get("fold_std", 0), 4),  # fold一致性
                    "source": c.get("source", ""),
                }
                for i, c in enumerate(lv3_candidates)
            ]
        }, f, indent=2, ensure_ascii=False)
    print(f"  - {OUT_DIR / 'candidates_lv3_recommended.json'}")

    # 生成报告
    print("\n" + "=" * 60)
    print("生成报告")
    print("=" * 60)
    print(f"\n总计生成候选:")
    print(f"  Level 1 (探索性): {len(lv1_candidates)} 条")
    print(f"  Level 2 (优化后): {len(lv2_candidates)} 条")
    print(f"  Level 3 (高置信度推荐): {len(lv3_candidates)} 条")

    print(f"\n概率分布:")
    for name, data in [("Level 1", lv1_candidates), ("Level 2", lv2_candidates), ("Level 3", lv3_candidates)]:
        probs = [c["prob"] for c in data]
        print(f"  {name}: mean={np.mean(probs):.3f}, std={np.std(probs):.3f}, max={max(probs):.3f}, min={min(probs):.3f}")

    print(f"\nTop 5 推荐候选:")
    for i, c in enumerate(lv3_candidates[:5], 1):
        print(f"  {i}. {c['seq']} (len={c['len']}, prob={c['prob']:.3f})")

    print(f"\n总计耗时: {(time.time() - t_start)/60:.1f} min")
    print(f"\n[完成] 结果保存至 {OUT_DIR}/")


if __name__ == "__main__":
    main()
