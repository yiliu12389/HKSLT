"""Video-to-text sign language translation fine-tuning (shared frontend + mBART/Qwen backends)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as data_mod
from dataset import VideoTextDataset, collate_video_text, load_valid_sentence_rows, split_sentence_rows
from label_norm import row_text
from video_encoder import VideoEncoder

QWEN_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use your expertise to provide the most precise translation. "
    "Provide the complete Chinese translation. Separate subtitle segments with spaces."
)
VIDEO_PLACEHOLDER = "<|video_placeholder|>"
SAFE_SDPA_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


# =============================================================================
# Shared Distributed, Data & Frontend Utilities
# =============================================================================


@dataclass(frozen=True)
class DistEnv:
    world: int
    rank: int
    local_rank: int
    device: torch.device

    @property
    def distributed(self) -> bool:
        return self.world > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(seed: int) -> DistEnv:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(hours=1))
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.enable_cudnn_sdp(False)
    else:
        device = torch.device("cpu")
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    return DistEnv(world=world, rank=rank, local_rank=local_rank, device=device)


def filter_valid_batch(
    indices: list[int], valid: torch.Tensor, env: DistEnv, *, min_valid: int = 1
) -> tuple[list[int], int] | None:
    valid_indices = [idx for idx, ok in zip(indices, valid.tolist()) if ok]
    min_count = torch.tensor(len(valid_indices), device=env.device, dtype=torch.long)
    invalid_total = torch.tensor(len(indices) - len(valid_indices), device=env.device, dtype=torch.long)
    if env.distributed:
        dist.all_reduce(min_count, op=dist.ReduceOp.MIN)
        dist.all_reduce(invalid_total, op=dist.ReduceOp.SUM)
    if int(min_count.item()) < min_valid:
        return None
    return valid_indices, int(invalid_total.item())


def gpu_reserved_gib(device: torch.device) -> float:
    return torch.cuda.max_memory_reserved(device) / (2 ** 30) if device.type == "cuda" else 0.0


def _compute_zh_metrics(preds: list[str], refs: list[str]) -> dict[str, float]:
    clipped = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    pred_len = ref_len = 0
    rouge_scores: list[float] = []
    for pred, ref in zip(preds, refs):
        pt = [c for c in pred if not c.isspace()]
        rt = [c for c in ref if not c.isspace()]
        pred_len += len(pt)
        ref_len += len(rt)
        for n in range(1, 5):
            pn = Counter(tuple(pt[i : i + n]) for i in range(len(pt) - n + 1))
            rn = Counter(tuple(rt[i : i + n]) for i in range(len(rt) - n + 1))
            clipped[n - 1] += sum((pn & rn).values())
            totals[n - 1] += sum(pn.values())
        if not pt or not rt:
            rouge_scores.append(0.0)
        else:
            prev = [0] * (len(rt) + 1)
            for ch in pt:
                cur = [0] * (len(rt) + 1)
                for j, rch in enumerate(rt, 1):
                    cur[j] = prev[j - 1] + 1 if ch == rch else (cur[j - 1] if cur[j - 1] >= prev[j] else prev[j])
                prev = cur
            lcs = prev[-1]
            p_r = lcs / len(pt)
            r_r = lcs / len(rt)
            rouge_scores.append(100.0 * (2.0 * p_r * r_r / (p_r + r_r)) if (p_r + r_r) > 0 else 0.0)
    bp = 0.0 if pred_len == 0 else (1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(1, pred_len)))
    precs = [clipped[i] / totals[i] if totals[i] > 0 else 0.0 for i in range(4)]
    bleus = []
    for k in range(1, 5):
        if bp == 0.0 or any(p <= 0.0 for p in precs[:k]):
            bleus.append(0.0)
        else:
            bleus.append(100.0 * bp * math.exp(sum(math.log(p) for p in precs[:k]) / k))
    rouge_l = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0
    return {"b1": bleus[0], "b2": bleus[1], "b3": bleus[2], "b4": bleus[3], "rouge_l": rouge_l}


def save_checkpoint(state: dict, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def update_checkpoint_epoch_end(path: Path, epoch: int, batch_in_epoch, epoch_complete: bool) -> None:
    state = torch.load(path, map_location="cpu", weights_only=False)
    state.update(epoch=epoch, batch_in_epoch=batch_in_epoch, epoch_complete=epoch_complete)
    save_checkpoint(state, path)


def load_dataset_splits(args) -> tuple[list[dict], list[dict], str]:
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if not all(row.get("split") in {"train", "val"} for row in rows):
            raise ValueError("Every manifest row must have split=train or split=val")
        train_rows = [r for r in rows if r["split"] == "train"]
        val_rows = [r for r in rows if r["split"] == "val"]
        source = f"jsonl_manifest:{args.manifest}"
    else:
        rows, _ = load_valid_sentence_rows(args.sentence_mappings, args.normal_skeleton)
        train_rows, val_rows = split_sentence_rows(rows, args.val_ratio, args.seed)
        source = "all_normal_skeleton_sentences"
    if not train_rows or not val_rows:
        raise ValueError("Training data must contain both train and val rows")
    return train_rows, val_rows, source


def build_video_encoder_from_clip(
    clip_checkpoint: dict, default_mbart: str | None = None, *, force_sign_proj: bool = False
) -> tuple[VideoEncoder, int, str, list[str]]:
    """Build VideoEncoder from a Stage-1 checkpoint.

    force_sign_proj=True always creates sign_emb; if the checkpoint lacks it, only
    sign_emb.* are randomly initialized and every other weight is loaded strictly.
    """
    saved_args = clip_checkpoint.get("args", {})
    visual_dim = int(saved_args.get("embed_dim", 1024))
    mbart_path = saved_args.get("mbart") or default_mbart
    if not mbart_path:
        raise ValueError("CLIP checkpoint args must contain 'mbart' model path")
    saved_video = clip_checkpoint["video_encoder"]
    ckpt_has_sign_emb = any(k.startswith("sign_emb.") for k in saved_video)
    sign_proj = force_sign_proj or ckpt_has_sign_emb
    inferred_head = "linear" if any(k.startswith("head.weight") for k in saved_video) else "identity"
    video = VideoEncoder(
        out_dim=visual_dim,
        head_type=saved_args.get("head_type", inferred_head),
        temporal_module=saved_args.get("temporal_module", "conv"),
        conv_type=2,
        global_layers=3,
        visual_encoder=mbart_path,
        dino_local_files_only=True,
        sign_proj=sign_proj,
    )
    new_sign_keys = video.load_pretrained(saved_video, allow_missing_sign_emb=force_sign_proj)
    return video, visual_dim, mbart_path, new_sign_keys


# =============================================================================
# Schedulers
# =============================================================================


class CosineWarmupScheduler:
    """Linear warmup followed by cosine decay based on optimizer step."""

    def __init__(self, optimizer, total_steps: int, warmup_steps: int = 500, min_lr_ratio: float = 0.1):
        self.optimizer = optimizer
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        self.current_step = 0
        self.step(0)

    def lr_scale(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if self.total_steps <= self.warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self, step: int) -> None:
        self.current_step = int(step)
        scale = self.lr_scale(self.current_step)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * scale

    def get_last_lr(self) -> list[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state: dict) -> None:
        saved_lrs = state.get("base_lrs")
        if saved_lrs is not None and len(saved_lrs) == len(self.optimizer.param_groups):
            self.base_lrs = [float(lr) for lr in saved_lrs]
        self.step(int(state["current_step"]))


class SampleProgressOneCycle:
    """One-cycle cosine LR based on the number of training samples consumed."""

    def __init__(self, optimizer, max_lrs: list[float], total_samples: int, pct_start: float = 0.3):
        self.optimizer = optimizer
        self.max_lrs = list(max_lrs)
        self.total_samples = max(1, int(total_samples))
        self.pct_start = float(pct_start)
        self.processed_samples = 0
        self.step(0)

    def step(self, processed_samples: int) -> None:
        self.processed_samples = int(processed_samples)
        progress = min(1.0, self.processed_samples / self.total_samples)
        if progress <= self.pct_start:
            phase = progress / self.pct_start
            fraction = (1 / 25) + (1 - 1 / 25) * (1 - math.cos(math.pi * phase)) / 2
        else:
            phase = (progress - self.pct_start) / (1 - self.pct_start)
            fraction = (1 / 10000) + (1 - 1 / 10000) * (1 + math.cos(math.pi * phase)) / 2
        for group, peak in zip(self.optimizer.param_groups, self.max_lrs):
            group["lr"] = peak * fraction

    def get_last_lr(self) -> list[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "processed_samples": self.processed_samples,
            "total_samples": self.total_samples,
            "max_lrs": self.max_lrs,
            "pct_start": self.pct_start,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["total_samples"] != self.total_samples:
            raise ValueError("Resume total_samples differs from the current run")
        self.step(state["processed_samples"])


# =============================================================================
# Backend 1: mBART (Joint Video Encoder + Residual Adapter + mBART Decoder)
# =============================================================================

_CONTENT_WORD_STOPWORDS = {
    "我們", "他們", "你們", "這個", "那個", "這些", "那些", "甚麼", "什麼",
    "能夠", "應該", "需要", "因為", "所以", "但是", "不過", "如果",
    "雖然", "而且", "以及", "或者", "另外", "同時", "其實", "就是",
    "正在", "非常", "很多", "一些", "所有",
    "一個", "兩個", "三個", "目前", "當時", "方面",
    "時候", "情況", "部分", "透過", "包括", "關於", "對於", "至於",
    "認為", "表示", "覺得", "看到", "大家", "今日",
    "都是", "其中", "是否", "有關", "相關", "更多",
    "一下", "只要", "多個", "一直", "一起去", "一開始",
    "用於", "更為", "一部分", "一時", "年起", "出了",
}
_CONTENT_WORD_FORBIDDEN_CHARS = set("的了是你我他她牠們吗嗎呢吧啊呀這那甚什麼么否")
_CONTENT_WORD_FORCE_ALLOW = {"不是"}
_ZH_MULTI_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]{2,}$")


class ContentWordAuxHead(nn.Module):
    """Dual-Softmax multi-label content-word supervision directly on visual memory."""

    def __init__(
        self,
        d_model: int,
        word_token_groups: list[list[int]],
        pos_weights: list[float],
        vocab_size: int,
        init_embeddings: torch.Tensor | None = None,
        freeze_head: bool = False,
        tau_t: float = 0.1,
        tau_u: float = 0.1,
        tie_decoder_emb: bool = False,
    ):
        super().__init__()
        num_words = len(word_token_groups)
        self.head = nn.Linear(d_model, num_words)
        if init_embeddings is not None:
            with torch.no_grad():
                for cls_idx, tids in enumerate(word_token_groups):
                    idx = torch.tensor(tids, dtype=torch.long)
                    self.head.weight[cls_idx].copy_(init_embeddings[idx].float().mean(dim=0))
        nn.init.constant_(self.head.bias, -3.0)
        if freeze_head or tie_decoder_emb:
            self.head.weight.requires_grad_(False)
        # Dual-softmax operates directly on cosine similarities without bias; freeze bias for DDP safety.
        self.head.bias.requires_grad_(False)

        tid_to_cls = torch.full((vocab_size,), -1, dtype=torch.long)
        max_g = max(len(tids) for tids in word_token_groups)
        proto_tids = torch.zeros((num_words, max_g), dtype=torch.long)
        proto_weights = torch.zeros((num_words, max_g), dtype=torch.float32)
        for cls_idx, tids in enumerate(word_token_groups):
            inv_n = 1.0 / float(len(tids))
            for g_idx, tid in enumerate(tids):
                tid_to_cls[int(tid)] = cls_idx
                proto_tids[cls_idx, g_idx] = int(tid)
                proto_weights[cls_idx, g_idx] = inv_n
        self.register_buffer("tid_to_cls", tid_to_cls)
        self.register_buffer("proto_tids", proto_tids)
        self.register_buffer("proto_weights", proto_weights)
        self.register_buffer("pos_weight", torch.tensor(pos_weights, dtype=torch.float32))
        self.num_words = num_words
        self.tau_t = float(tau_t)
        self.tau_u = float(tau_u)
        self.tie_decoder_emb = bool(tie_decoder_emb)

    @classmethod
    def from_rows(
        cls,
        rows: list[dict],
        tokenizer,
        d_model: int,
        max_words: int = 3000,
        max_pos_weight: float = 15.0,
        init_embeddings: torch.Tensor | None = None,
        freeze_head: bool = False,
        tau_t: float = 0.1,
        tau_u: float = 0.1,
        tie_decoder_emb: bool = False,
        single_char_whitelist: set[str] | None = None,
    ) -> "ContentWordAuxHead":
        special_ids = set(tokenizer.all_special_ids)
        tid_to_word: dict[int, str] = {}
        word_to_tids: dict[str, list[int]] = {}
        sc_allow = single_char_whitelist or set()
        for tid in range(tokenizer.vocab_size):
            if tid in special_ids:
                continue
            w = tokenizer.decode([tid]).strip()
            is_multi = (
                w in _CONTENT_WORD_FORCE_ALLOW
                or (
                    _ZH_MULTI_CHAR_RE.match(w) is not None
                    and w not in _CONTENT_WORD_STOPWORDS
                    and not any(ch in _CONTENT_WORD_FORBIDDEN_CHARS for ch in w)
                )
            )
            is_single = (len(w) == 1 and w in sc_allow)
            if is_multi or is_single:
                tid_to_word[tid] = w
                word_to_tids.setdefault(w, []).append(tid)

        counts: Counter[str] = Counter()
        for start in range(0, len(rows), 512):
            texts = [row_text(r) for r in rows[start : start + 512]]
            encoded = tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
            for seq in encoded:
                seen_words = {tid_to_word[tid] for tid in seq if tid in tid_to_word}
                for w in seen_words:
                    counts[w] += 1

        selected = [(w, c) for w, c in counts.most_common(max_words) if c >= 3]
        if not selected:
            raise ValueError("ContentWordAuxHead found no content words with frequency >= 3")
        n_rows = max(1, len(rows))
        word_groups = [word_to_tids[w] for w, _ in selected]
        pos_weights = [min(float(max_pos_weight), float(n_rows - c) / max(1.0, float(c))) for _, c in selected]
        return cls(
            d_model=d_model,
            word_token_groups=word_groups,
            pos_weights=pos_weights,
            vocab_size=tokenizer.vocab_size,
            init_embeddings=init_embeddings,
            freeze_head=freeze_head,
            tau_t=tau_t,
            tau_u=tau_u,
            tie_decoder_emb=tie_decoder_emb,
        )

    def forward(
        self,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        ids: torch.Tensor,
        text_mask: torch.Tensor,
        prototype_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid_t = memory_mask.bool().unsqueeze(-1)  # [B, Tv, 1]
        if self.tie_decoder_emb and prototype_source is not None:
            w_src = prototype_source.float()
            proto_w = (w_src[self.proto_tids] * self.proto_weights.unsqueeze(-1)).sum(dim=1)  # [U, D]
        else:
            proto_w = self.head.weight.float()
        mem_n = F.normalize(memory.float(), p=2, dim=-1)
        w_n = F.normalize(proto_w, p=2, dim=-1)
        sim = F.linear(mem_n, w_n, None)  # [B, Tv, U]
        s_t = torch.softmax((sim / self.tau_t).masked_fill(~valid_t, -1e9), dim=1) * valid_t
        s_u = torch.softmax(sim / self.tau_u, dim=-1) * valid_t
        scores = (s_t * s_u).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)  # E_hat in (0, 1), [B, U]

        cls_ids = self.tid_to_cls[ids.clamp(0, len(self.tid_to_cls) - 1)]
        valid = text_mask.bool() & cls_ids.ge(0)
        targets = torch.zeros_like(scores)
        b_idx, t_idx = valid.nonzero(as_tuple=True)
        if len(b_idx) > 0:
            targets[b_idx, cls_ids[b_idx, t_idx]] = 1.0
        if not self.training:
            ranks: list[int] = []
            with torch.no_grad():
                for b in range(scores.shape[0]):
                    pos_cls = targets[b].nonzero(as_tuple=True)[0]
                    if len(pos_cls) > 0:
                        pos_scores = scores[b, pos_cls]
                        r = (scores[b].unsqueeze(0) > pos_scores.unsqueeze(1)).sum(dim=1) + 1
                        ranks.extend(r.tolist())
            self.last_ranks = ranks
        with torch.amp.autocast(device_type=scores.device.type, enabled=False):
            return F.binary_cross_entropy(scores.float(), targets.float())


class VideoMBartTranslator(nn.Module):
    def __init__(
        self,
        video_encoder: VideoEncoder,
        text_decoder: nn.Module,
        word_aux: ContentWordAuxHead | None = None,
        freeze_video: bool = False,
        text_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.video_encoder = video_encoder
        self.text_decoder = text_decoder
        self.word_aux = word_aux
        self.text_encoder = text_encoder
        self.freeze_video = bool(freeze_video)
        self.last_seq2seq_loss: float = 0.0
        self.last_word_bce: float = 0.0
        if video_encoder.sign_emb is None:
            raise ValueError("mBART backend expects VideoEncoder(sign_proj=True)")

    def video_memory(self, frames: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory, token_lengths = self.video_encoder.encode_tokens(frames, lengths, include_cls=False)
        mask = torch.arange(memory.shape[1], device=memory.device)[None] < token_lengths[:, None]
        return memory, mask.long()

    def forward(
        self, frames: torch.Tensor, lengths: torch.Tensor, ids: torch.Tensor, text_mask: torch.Tensor,
        label_smoothing: float = 0.0, word_dropout: float = 0.0, mask_token_id: int | None = None,
        word_bce_weight: float = 0.0, word_bce_only: bool = False,
    ) -> torch.Tensor:
        with sdpa_kernel(SAFE_SDPA_BACKENDS):
            if self.freeze_video:
                with torch.no_grad():
                    memory, memory_mask = self.video_memory(frames, lengths)
            else:
                memory, memory_mask = self.video_memory(frames, lengths)
            proto_src = self.text_decoder.lm_head.weight if hasattr(self.text_decoder, "lm_head") else None
            if word_bce_only:
                if self.word_aux is None:
                    raise ValueError("--word-bce-only requires ContentWordAuxHead")
                word_bce = self.word_aux(memory, memory_mask, ids, text_mask, prototype_source=proto_src)
                self.last_seq2seq_loss = 0.0
                self.last_word_bce = float(word_bce.detach())
                scale = float(word_bce_weight) if (self.training and word_bce_weight > 0.0) else 1.0
                return word_bce * scale
            labels = ids.masked_fill(~text_mask.bool(), -100)
            if self.text_encoder is not None:
                if self.word_aux is None or word_bce_weight <= 0.0:
                    raise ValueError("--text-ae-from requires --word-bce-weight > 0")
                word_bce = self.word_aux(memory, memory_mask, ids, text_mask, prototype_source=proto_src)
                if not self.training:
                    self.last_seq2seq_loss = 0.0
                    self.last_word_bce = float(word_bce.detach())
                    return word_bce
                text_memory = self.text_encoder(
                    input_ids=ids, attention_mask=text_mask.long(), return_dict=True
                ).last_hidden_state
                text_ae_loss, _ = self.text_decoder(
                    input_ids=ids, attention_mask=text_mask, memory=text_memory,
                    memory_mask=text_mask, labels=labels, detach_memory=False,
                    label_smoothing=label_smoothing, word_dropout=word_dropout, mask_token_id=mask_token_id,
                )
                self.last_seq2seq_loss = float(text_ae_loss.detach())
                self.last_word_bce = float(word_bce.detach())
                return text_ae_loss + float(word_bce_weight) * word_bce
            loss, _ = self.text_decoder(
                input_ids=ids, attention_mask=text_mask, memory=memory,
                memory_mask=memory_mask, labels=labels, detach_memory=False,
                label_smoothing=label_smoothing, word_dropout=word_dropout, mask_token_id=mask_token_id,
            )
            self.last_seq2seq_loss = float(loss.detach())
            if self.word_aux is not None and word_bce_weight > 0.0:
                word_bce = self.word_aux(memory, memory_mask, ids, text_mask, prototype_source=proto_src)
                self.last_word_bce = float(word_bce.detach())
                if self.training:
                    loss = loss + float(word_bce_weight) * word_bce
            else:
                self.last_word_bce = 0.0
        return loss

    @torch.no_grad()
    def generate(self, frames: torch.Tensor, lengths: torch.Tensor, start_id: int, eos_id: int, max_new_tokens: int) -> torch.Tensor:
        memory, memory_mask = self.video_memory(frames, lengths)
        ids = torch.full((len(frames), 1), start_id, dtype=torch.long, device=frames.device)
        past = None
        finished = torch.zeros(len(frames), dtype=torch.bool, device=frames.device)
        for _ in range(max_new_tokens):
            out = self.text_decoder.text_decoder(
                input_ids=ids[:, -1:] if past is not None else ids,
                encoder_hidden_states=memory, encoder_attention_mask=memory_mask,
                past_key_values=past, use_cache=True, return_dict=True,
            )
            past = out.past_key_values
            logits = self.text_decoder.lm_head(out.last_hidden_state[:, -1]) + self.text_decoder.final_logits_bias
            next_id = torch.where(finished, eos_id, logits.argmax(-1))
            ids = torch.cat((ids, next_id[:, None]), dim=1)
            finished |= next_id.eq(eos_id)
            if bool(finished.all()):
                break
        return ids


class MBartBackend:
    def __init__(self, args: argparse.Namespace, env: DistEnv, video: VideoEncoder, clip: dict, mbart_path: str, steps_per_epoch: int, train_rows: list[dict] | None = None):
        from text_decoder import TextDecoder

        self.args, self.env = args, env
        self.tokenizer = AutoTokenizer.from_pretrained(mbart_path, src_lang="zh_CN", local_files_only=True)
        self.start_id = self.tokenizer.lang_code_to_id["zh_CN"]
        self.eos_id = self.tokenizer.eos_token_id
        self.mask_id = self.tokenizer.mask_token_id if self.tokenizer.mask_token_id is not None else self.tokenizer.unk_token_id
        decoder = TextDecoder(mbart_path, init_mode="pretrained")
        if "text_decoder" in clip:
            decoder.load_state_dict(clip["text_decoder"], strict=True)

        self.word_bce_only = bool(getattr(args, "word_bce_only", False))
        word_aux = None
        if getattr(args, "word_bce_weight", 0.0) > 0.0 or self.word_bce_only:
            if not train_rows:
                raise ValueError("--word-bce-weight > 0 or --word-bce-only requires train_rows to build content-word vocab")
            sc_whitelist: set[str] | None = None
            sc_file = getattr(args, "word_bce_single_char_file", None)
            if sc_file:
                with open(sc_file, encoding="utf-8") as f:
                    sc_whitelist = {line.strip() for line in f if len(line.strip()) == 1}
            word_aux = ContentWordAuxHead.from_rows(
                train_rows,
                self.tokenizer,
                d_model=int(decoder.config.d_model),
                max_words=int(args.word_bce_vocab_size),
                max_pos_weight=float(args.word_bce_pos_weight),
                init_embeddings=decoder.lm_head.weight.detach().cpu(),
                freeze_head=bool(args.word_bce_freeze_head),
                tau_t=float(getattr(args, "word_bce_tau_t", 0.1)),
                tau_u=float(getattr(args, "word_bce_tau_u", 0.1)),
                tie_decoder_emb=bool(getattr(args, "word_bce_tie_decoder_emb", False)),
                single_char_whitelist=sc_whitelist,
            )

        self.freeze_video = bool(getattr(args, "freeze_video_encoder", False))
        if self.freeze_video and self.word_bce_only:
            raise ValueError("--freeze-video-encoder cannot be combined with --word-bce-only")

        # CLS and the CLIP retrieval head are unused in the seq2seq path.
        video.cls_token.requires_grad_(False)
        for p in video.head.parameters():
            p.requires_grad_(False)
        if self.freeze_video:
            for p in video.parameters():
                p.requires_grad_(False)
        if self.word_bce_only:
            # Skip decoder completely so DDP(find_unused_parameters=False) stays valid and zero-overhead.
            for p in decoder.parameters():
                p.requires_grad_(False)
        video.configure_frame_checkpointing(frame_chunk=args.frame_chunk, checkpoint_chunks=not self.freeze_video)

        text_encoder = None
        text_ae_from = getattr(args, "text_ae_from", None)
        if text_ae_from:
            from transformers import MBartForConditionalGeneration
            text_encoder = MBartForConditionalGeneration.from_pretrained(mbart_path, local_files_only=True).get_encoder()
            if text_ae_from.lower() != "scratch":
                ae_ckpt = torch.load(text_ae_from, map_location="cpu", weights_only=False, mmap=True)
                if "text_encoder" in ae_ckpt:
                    text_encoder.load_state_dict(ae_ckpt["text_encoder"], strict=True)
                elif "text_tower" in ae_ckpt:
                    enc_sd = {k[len("encoder."):]: v for k, v in ae_ckpt["text_tower"].items() if k.startswith("encoder.")}
                    text_encoder.load_state_dict(enc_sd, strict=True)
                else:
                    raise ValueError(f"{text_ae_from} has neither 'text_encoder' nor 'text_tower'")
                del ae_ckpt
            # Tie shared vocabulary embeddings across text_encoder and text_decoder.
            text_encoder.embed_tokens.weight = decoder.lm_head.weight

        self.module = VideoMBartTranslator(
            video, decoder, word_aux=word_aux, freeze_video=self.freeze_video, text_encoder=text_encoder
        ).to(env.device)
        if env.distributed:
            ddp_kwargs = {"device_ids": [env.local_rank]} if env.device.type == "cuda" else {}
            self.model: nn.Module = nn.parallel.DistributedDataParallel(self.module, find_unused_parameters=False, **ddp_kwargs)
        else:
            self.model = self.module

        sign_params = [p for p in video.sign_emb.parameters() if p.requires_grad]
        if word_aux is not None:
            sign_params += [p for p in word_aux.parameters() if p.requires_grad]
        sign_ids = {id(p) for p in sign_params}
        video_params = [p for p in video.parameters() if p.requires_grad and id(p) not in sign_ids]
        param_groups = []
        self._video_pg: int | None = None
        self._sign_pg: int | None = None
        self._decoder_pg: int | None = None
        if video_params:
            self._video_pg = len(param_groups)
            param_groups.append({"params": video_params, "lr": args.lr_video})
        if sign_params:
            self._sign_pg = len(param_groups)
            param_groups.append({"params": sign_params, "lr": args.lr_projector})
        if not self.word_bce_only:
            decoder_params = [p for p in self.module.text_decoder.parameters() if p.requires_grad and id(p) not in sign_ids]
            seen_ids = sign_ids | {id(p) for p in decoder_params}
            if self.module.text_encoder is not None:
                decoder_params += [p for p in self.module.text_encoder.parameters() if p.requires_grad and id(p) not in seen_ids]
            if decoder_params:
                self._decoder_pg = len(param_groups)
                param_groups.append({"params": decoder_params, "lr": args.lr_decoder})
        if not param_groups:
            raise ValueError("No trainable parameters selected")
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        self.total_steps = args.max_steps if args.max_steps else args.epochs * steps_per_epoch
        self.scheduler = CosineWarmupScheduler(
            self.optimizer, self.total_steps, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio
        )
        self.best_val = float("inf")
        self.best_bleu = -1.0
        self.decoder_frozen = self.word_bce_only
        self.has_word_bce = word_aux is not None
        self.skipped_grad_batches = 0
        self.consecutive_bad_grads = 0

    def load_checkpoint(self, path: str) -> tuple[int, int]:
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if not any(k.startswith("sign_emb.") for k in state["video_encoder"]):
            raise ValueError("Checkpoint predates video_encoder.sign_emb; start fresh with --init-from")
        self.module.video_encoder.load_state_dict(state["video_encoder"], strict=True)
        self.module.text_decoder.load_state_dict(state["text_decoder"], strict=True)
        if self.module.word_aux is not None and "word_aux" in state:
            self.module.word_aux.load_state_dict(state["word_aux"], strict=True)
        if self.module.text_encoder is not None and "text_encoder" in state:
            self.module.text_encoder.load_state_dict(state["text_encoder"], strict=True)
            self.module.text_encoder.embed_tokens.weight = self.module.text_decoder.lm_head.weight
        self.optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + int(bool(state.get("epoch_complete", True)))
        global_step = int(state["global_step"])
        self.best_val = float(state.get("best_val", float("inf")))
        self.best_bleu = float(state.get("best_bleu", -1.0))
        if "scheduler" in state:
            self.scheduler.load_state_dict(state["scheduler"])
        else:
            self.scheduler.step(global_step)
        return start_epoch, global_step

    def set_train_mode(self) -> None:
        self.model.train()
        if self.freeze_video:
            self.module.video_encoder.eval()

    def set_eval_mode(self) -> None:
        self.model.eval()

    def set_epoch(self, epoch: int) -> None:
        if self.word_bce_only:
            self.decoder_frozen = True
            return
        self.decoder_frozen = epoch < int(getattr(self.args, "freeze_decoder_epochs", 0))
        if self.decoder_frozen:
            self.optimizer.param_groups[-1]["lr"] = 0.0
        else:
            self.scheduler.step(self.scheduler.current_step)

    def compute_loss(self, frames: torch.Tensor, lengths: torch.Tensor, rows: list[dict], indices: list[int], *, eval_mode: bool = False) -> tuple[torch.Tensor, int]:
        ids, text_mask = data_mod.text_inputs(self.tokenizer, rows, indices, self.env.device, self.args.max_text_length)
        net = self.module if eval_mode else self.model
        ls = 0.0 if eval_mode else float(self.args.label_smoothing)
        wd = 0.0 if eval_mode else float(self.args.decoder_word_dropout)
        wbce = float(getattr(self.args, "word_bce_weight", 0.0))
        loss = net(
            frames, lengths, ids, text_mask, label_smoothing=ls, word_dropout=wd,
            mask_token_id=self.mask_id, word_bce_weight=wbce, word_bce_only=self.word_bce_only,
        )
        is_word_eval = self.word_bce_only or (eval_mode and self.module.text_encoder is not None)
        weight_count = len(indices) if is_word_eval else int(text_mask.sum())
        return loss, weight_count

    def backward_and_step(
        self, loss: torch.Tensor, tokens: int, batch_size_raw: int, global_step: int,
        epoch: int, batch_idx: int, valid_indices: list[int], lengths: torch.Tensor,
    ) -> bool:
        global_tokens = torch.tensor(tokens, device=self.env.device, dtype=torch.float64)
        if self.env.distributed:
            dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        # Scale so DDP's rank-average equals exact global token-mean gradient.
        loss_scale = (tokens * self.env.world) / max(1.0, float(global_tokens.item()))
        (loss * loss_scale).backward()

        if self.decoder_frozen and not self.word_bce_only:
            for p in self.module.text_decoder.parameters():
                p.grad = None
            self.optimizer.param_groups[-1]["lr"] = 0.0

        params = [p for p in self.module.parameters() if p.grad is not None]
        grad_norm = nn.utils.get_total_norm([p.grad for p in params])
        finite = torch.isfinite(grad_norm).to(torch.int32)
        if self.env.distributed:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            self.skipped_grad_batches += 1
            self.consecutive_bad_grads += 1
            bad = [n for n, p in self.module.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            print(
                f"skip_nonfinite_grad epoch={epoch} step={global_step} batch={batch_idx} "
                f"rank={self.env.rank} loss={loss.item():.6f} grad_norm={grad_norm.item()} "
                f"skipped_total={self.skipped_grad_batches} bad={bad[:8]} sample_indices={valid_indices}",
                flush=True,
            )
            self.optimizer.zero_grad(set_to_none=True)
            if self.consecutive_bad_grads >= 3:
                raise RuntimeError("Three consecutive mBART batches had non-finite gradients")
            return False

        self.consecutive_bad_grads = 0
        if global_step == 0:
            norms = [
                sum(float(p.grad.detach().float().norm()) ** 2 for p in part.parameters() if p.grad is not None) ** 0.5
                for part in (self.module.video_encoder, self.module.text_decoder)
            ]
            if self.env.is_main:
                print(f"first_step_grad_norms video={norms[0]:.4f} decoder={norms[1]:.4f}", flush=True)
            video_ok = self.freeze_video or (math.isfinite(norms[0]) and norms[0] > 0)
            decoder_ok = self.decoder_frozen or (math.isfinite(norms[1]) and norms[1] > 0)
            if not (video_ok and decoder_ok):
                raise RuntimeError(f"Missing or non-finite joint gradients: {norms}")

        nn.utils.clip_grads_with_norm_(params, self.args.clip_grad, grad_norm)
        self.optimizer.step()
        self.scheduler.step(global_step + 1)
        if self.decoder_frozen and not self.word_bce_only:
            self.optimizer.param_groups[-1]["lr"] = 0.0
        return True

    def generate_text(self, frames: torch.Tensor, lengths: torch.Tensor) -> str:
        pred = self.module.generate(frames, lengths, self.start_id, self.eos_id, self.args.max_generation_length)
        return self.tokenizer.decode(pred[0], skip_special_tokens=True)

    def score_and_update(self, examples: list[tuple[int, str, str]], val_loss: float) -> tuple[str, float, bool]:
        bleu = -1.0
        metric_str = "val_bleu=-1.00"
        if examples:
            m = _compute_zh_metrics([p for _, p, _ in examples], [r for _, _, r in examples])
            bleu = m["b4"]
            if bleu > self.best_bleu:
                self.best_bleu = bleu
            metric_str = f"val_b1={m['b1']:.2f} val_b2={m['b2']:.2f} val_b3={m['b3']:.2f} val_b4={m['b4']:.2f} val_rouge_l={m['rouge_l']:.2f}"
        improved = val_loss < self.best_val
        if improved:
            self.best_val = val_loss
        return metric_str, bleu, improved

    def checkpoint_state(self, *, epoch: int, batch_in_epoch: int, epoch_complete: bool, global_step: int, val_loss: float, metric: float) -> dict:
        state = {
            "video_encoder": self.module.video_encoder.state_dict(),
            "text_decoder": self.module.text_decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": epoch_complete,
            "global_step": global_step,
            "val_bleu": metric,
            "val_loss": val_loss,
            "best_val": self.best_val,
            "best_bleu": self.best_bleu,
            "args": vars(self.args),
        }
        if self.module.word_aux is not None:
            state["word_aux"] = self.module.word_aux.state_dict()
        if self.module.text_encoder is not None:
            state["text_encoder"] = self.module.text_encoder.state_dict()
        return state

    def lr_log_str(self) -> str:
        lrs = self.scheduler.get_last_lr()
        vid_lr = 0.0 if self._video_pg is None else lrs[self._video_pg]
        dec_lr = 0.0 if self._decoder_pg is None else lrs[self._decoder_pg]
        return f"lr_video={vid_lr:.2e} lr_decoder={dec_lr:.2e}"

    def lr_scalars(self) -> dict[str, float]:
        lrs = self.scheduler.get_last_lr()
        vid_lr = 0.0 if self._video_pg is None else lrs[self._video_pg]
        sign_lr = 0.0 if self._sign_pg is None else lrs[self._sign_pg]
        dec_lr = 0.0 if self._decoder_pg is None else lrs[self._decoder_pg]
        return {"lr/video": vid_lr, "lr/sign_emb": sign_lr, "lr/decoder": dec_lr}

    def summary_str(self) -> str:
        if self.word_bce_only:
            trainable = "video_encoder(incl. sign_emb),word_aux"
        elif self.module.text_encoder is not None:
            trainable = "video_encoder(word_aux_only)+text_encoder,text_decoder(text_ae)"
        elif self.freeze_video:
            trainable = "text_decoder"
        else:
            trainable = "video_encoder(incl. sign_emb),text_decoder"
        return (
            f"backend=mbart trainable={trainable} "
            f"freeze_video_encoder={self.freeze_video} "
            f"lr_video={self.args.lr_video} lr_projector={self.args.lr_projector} "
            f"lr_decoder={self.args.lr_decoder} label_smoothing={self.args.label_smoothing} "
            f"decoder_word_dropout={self.args.decoder_word_dropout} "
            f"freeze_decoder_epochs={self.args.freeze_decoder_epochs} "
            f"word_bce_only={self.word_bce_only} "
            f"word_bce_weight={self.args.word_bce_weight} "
            f"word_bce_freeze_head={bool(self.args.word_bce_freeze_head)} "
            f"word_bce_tie_emb={bool(getattr(self.args, 'word_bce_tie_decoder_emb', False))} "
            f"word_bce_words={self.module.word_aux.num_words if self.module.word_aux is not None else 0} "
            f"warmup_steps={self.args.warmup_steps} "
            f"total_steps={self.total_steps} min_lr_ratio={self.args.min_lr_ratio}"
        )


# =============================================================================
# Backend 2: Qwen (Frozen Video Encoder + Trainable Projector + Frozen Qwen)
# =============================================================================


def chat_template_parts(tokenizer) -> tuple[list[int], list[int]]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": QWEN_SYSTEM_PROMPT}, {"role": "user", "content": VIDEO_PLACEHOLDER}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if rendered.count(VIDEO_PLACEHOLDER) != 1:
        raise ValueError("Qwen chat template did not preserve the video placeholder")
    before, after = rendered.split(VIDEO_PLACEHOLDER)
    return (
        tokenizer(before, add_special_tokens=False)["input_ids"],
        tokenizer(after, add_special_tokens=False)["input_ids"],
    )


def chat_sequences(tokenizer, texts: list[str], max_length: int, device: torch.device, template_parts: tuple[list[int], list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prefix_ids, suffix_ids = template_parts
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    tails, tail_labels = [], []
    for text in texts:
        target = tokenizer(text, add_special_tokens=False)["input_ids"]
        if max_length and len(prefix_ids) + len(suffix_ids) + len(target) + 1 > max_length:
            raise ValueError("Target subtitle exceeds --max-text-length; refusing to truncate it")
        target = target + [end_id]
        tails.append(list(suffix_ids) + target)
        tail_labels.append([-100] * len(suffix_ids) + target)
    width = max(map(len, tails))
    prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device)[None].expand(len(texts), -1)
    ids = torch.full((len(texts), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for row, (tail, target) in enumerate(zip(tails, tail_labels)):
        ids[row, : len(tail)] = torch.tensor(tail, dtype=torch.long)
        mask[row, : len(tail)] = 1
        labels[row, : len(target)] = torch.tensor(target, dtype=torch.long)
    return prefix, ids.to(device), mask.to(device), labels.to(device)


class VideoProjector(nn.Module):
    def __init__(self, visual_dim: int, qwen_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(visual_dim, qwen_dim), nn.GELU(), nn.Linear(qwen_dim, qwen_dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.layers(tokens.to(self.layers[0].weight.dtype))


class VideoQwenTranslator(nn.Module):
    def __init__(self, video_encoder: VideoEncoder, projector: VideoProjector, qwen: nn.Module, *, train_video: bool = False):
        super().__init__()
        self.video_encoder = video_encoder
        self.projector = projector
        self.qwen = qwen
        self.train_video = bool(train_video)

    def visual_prefix(self, frames: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grad_video = torch.is_grad_enabled() and self.train_video
        with torch.set_grad_enabled(grad_video), sdpa_kernel(SAFE_SDPA_BACKENDS):
            tokens, token_lengths = self.video_encoder.encode_tokens(
                frames, lengths, include_cls=False, penultimate_tokens=False
            )
        prefix = self.projector(tokens)
        if prefix.shape[0] == 1:
            prefix = prefix[:, : int(token_lengths[0])]
        mask = torch.arange(prefix.shape[1], device=prefix.device)[None] < token_lengths[:, None]
        return prefix, mask.long()

    def forward(self, frames, lengths, prefix_ids, tail_ids, tail_mask, labels) -> torch.Tensor:
        visual, visual_mask = self.visual_prefix(frames, lengths)
        emb = self.qwen.get_input_embeddings()
        inputs_embeds = torch.cat((emb(prefix_ids), visual, emb(tail_ids)), dim=1)
        prefix_mask = torch.ones(prefix_ids.shape, dtype=tail_mask.dtype, device=tail_mask.device)
        attention_mask = torch.cat((prefix_mask, visual_mask, tail_mask), dim=1)
        ignored = labels.new_full((labels.shape[0], prefix_ids.shape[1] + visual.shape[1]), -100)
        return self.qwen(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            labels=torch.cat((ignored, labels), dim=1), use_cache=False, return_dict=True,
        ).loss

    @torch.no_grad()
    def generate(self, frames, lengths, tokenizer, max_new_tokens: int, template_parts: tuple[list[int], list[int]]) -> torch.Tensor:
        visual, visual_mask = self.visual_prefix(frames, lengths)
        prefix_ids, suffix_ids = template_parts
        emb = self.qwen.get_input_embeddings()
        bs = visual.shape[0]
        p_ids = torch.tensor(prefix_ids, device=visual.device)[None].expand(bs, -1)
        s_ids = torch.tensor(suffix_ids, device=visual.device)[None].expand(bs, -1)
        inputs_embeds = torch.cat((emb(p_ids), visual, emb(s_ids)), dim=1)
        ones_p = torch.ones(p_ids.shape, dtype=torch.long, device=visual.device)
        ones_s = torch.ones(s_ids.shape, dtype=torch.long, device=visual.device)
        return self.qwen.generate(
            inputs_embeds=inputs_embeds, attention_mask=torch.cat((ones_p, visual_mask, ones_s), dim=1),
            max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        )


class QwenBackend:
    def __init__(self, args: argparse.Namespace, env: DistEnv, video: VideoEncoder, visual_dim: int, steps_per_epoch: int):
        from transformers import AutoModelForCausalLM

        self.args, self.env = args, env
        self.tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.template_parts = chat_template_parts(self.tokenizer)

        dtype = torch.bfloat16 if env.device.type == "cuda" else torch.float32
        qwen = AutoModelForCausalLM.from_pretrained(args.qwen_model, torch_dtype=dtype, local_files_only=True)
        qwen.config.use_cache = False
        self.use_qwen_lora = bool(getattr(args, "qwen_lora", False))
        if self.use_qwen_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=int(args.qwen_lora_r),
                lora_alpha=int(args.qwen_lora_alpha),
                lora_dropout=float(args.qwen_lora_dropout),
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            qwen = get_peft_model(qwen, lora_cfg)
        if args.gradient_checkpointing:
            qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self.use_qwen_lora:
                qwen.enable_input_require_grads()

        projector = VideoProjector(visual_dim, qwen.config.hidden_size).to(dtype=dtype)
        if args.init_projector:
            proj_state = torch.load(args.init_projector, map_location="cpu", weights_only=False)
            projector.load_state_dict(proj_state["projector"], strict=True)
        self.unfreeze_video = bool(args.unfreeze_video)
        self.module = VideoQwenTranslator(video, projector, qwen, train_video=self.unfreeze_video).to(env.device)
        self.model = self.module
        for p in self.module.video_encoder.parameters():
            p.requires_grad_(False)
        qwen_params: list[nn.Parameter] = []
        for name, p in self.module.qwen.named_parameters():
            if self.use_qwen_lora and "lora_" in name:
                p.requires_grad_(True)
                qwen_params.append(p)
            else:
                p.requires_grad_(False)
        video_params: list[nn.Parameter] = []
        if self.unfreeze_video:
            self.module.video_encoder.configure_frame_checkpointing(
                frame_chunk=int(getattr(args, "frame_chunk", 512)), checkpoint_chunks=True
            )
            for name, p in self.module.video_encoder.dino.named_parameters():
                if "lora_" in name:
                    p.requires_grad_(True)
                    video_params.append(p)
            unfrozen_modules = [self.module.video_encoder.temporal, self.module.video_encoder.trans_encoder]
            if self.module.video_encoder.sign_emb is not None:
                unfrozen_modules.append(self.module.video_encoder.sign_emb)
            for mod in unfrozen_modules:
                for p in mod.parameters():
                    p.requires_grad_(True)
                    video_params.append(p)
        proj_params = list(self.module.projector.parameters())
        self.trainable_params = video_params + proj_params + qwen_params
        if env.distributed:
            for p in self.trainable_params:
                dist.broadcast(p.data, src=0)

        param_groups: list[dict] = []
        max_lrs: list[float] = []
        self._lr_names: list[str] = []
        if self.unfreeze_video:
            param_groups.append({"params": video_params, "lr": args.lr_video})
            max_lrs.append(args.lr_video)
            self._lr_names.append("video")
        param_groups.append({"params": proj_params, "lr": args.lr_projector})
        max_lrs.append(args.lr_projector)
        self._lr_names.append("projector")
        if self.use_qwen_lora:
            param_groups.append({"params": qwen_params, "lr": args.lr_qwen})
            max_lrs.append(args.lr_qwen)
            self._lr_names.append("qwen")
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        self.steps_per_epoch = steps_per_epoch
        self.total_samples = args.epochs * steps_per_epoch * args.batch_size * env.world
        self.scheduler = SampleProgressOneCycle(
            self.optimizer, max_lrs, self.total_samples, pct_start=args.pct_start
        )
        self.processed_samples = 0
        self.best_val = float("inf")

    def load_checkpoint(self, path: str) -> tuple[int, int]:
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        if int(state.get("world", 1)) != self.env.world:
            raise ValueError("Resume checkpoint uses a different GPU count")
        if "projector" in state:
            self.module.projector.load_state_dict(state["projector"], strict=True)
            if "video_encoder" in state:
                self.module.video_encoder.load_state_dict(state["video_encoder"], strict=True)
            if "qwen_lora" in state:
                self.module.qwen.load_state_dict(state["qwen_lora"], strict=False)
        else:
            self.module.load_state_dict(state["model"], strict=True)
        saved_opt = state["optimizer"]
        if len(saved_opt["param_groups"]) == 3 and len(self.optimizer.param_groups) == 1:
            grp = saved_opt["param_groups"][1]
            saved_opt = {"state": {k: v for k, v in saved_opt["state"].items() if k in grp["params"]}, "param_groups": [grp]}
        self.optimizer.load_state_dict(saved_opt)
        start_epoch = int(state["epoch"]) + int(bool(state.get("epoch_complete", False)))
        global_step = int(state.get("global_step", 0))
        self.best_val = float(state.get("best_val", float("inf")))
        self.processed_samples = int(state.get("processed_samples", start_epoch * self.steps_per_epoch * self.args.batch_size * self.env.world))
        if "scheduler" in state and "processed_samples" in state["scheduler"]:
            self.scheduler.load_state_dict(state["scheduler"])
        else:
            self.scheduler.step(self.processed_samples)
        return start_epoch, global_step

    def set_train_mode(self) -> None:
        self.module.train()
        if self.unfreeze_video:
            self.module.video_encoder.train()
        else:
            self.module.video_encoder.eval()
        # HuggingFace gradient_checkpointing only activates when qwen.training is True;
        # Qwen2.5 has no dropout/BatchNorm so train() is numerically identical to eval().
        if not self.args.gradient_checkpointing and not self.use_qwen_lora:
            self.module.qwen.eval()
        self.module.projector.train()

    def set_eval_mode(self) -> None:
        self.module.eval()

    def compute_loss(self, frames: torch.Tensor, lengths: torch.Tensor, rows: list[dict], indices: list[int], *, eval_mode: bool = False) -> tuple[torch.Tensor, int]:
        texts = [row_text(rows[i]) for i in indices]
        prefix_ids, tail_ids, tail_mask, labels = chat_sequences(
            self.tokenizer, texts, self.args.max_text_length, self.env.device, self.template_parts
        )
        loss = self.module(frames, lengths, prefix_ids, tail_ids, tail_mask, labels)
        return loss, int(labels.ne(-100).sum())

    def backward_and_step(
        self, loss: torch.Tensor, tokens: int, batch_size_raw: int, global_step: int,
        epoch: int, batch_idx: int, valid_indices: list[int], lengths: torch.Tensor,
    ) -> bool:
        (loss * tokens).backward()
        global_tokens = torch.tensor(tokens, device=self.env.device, dtype=torch.float64)
        if self.env.distributed:
            dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        for p in self.trainable_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if self.env.distributed:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(max(1.0, float(global_tokens.item())))
        nn.utils.clip_grad_norm_(self.trainable_params, self.args.clip_grad)
        self.processed_samples += batch_size_raw * self.env.world
        self.scheduler.step(self.processed_samples)
        self.optimizer.step()
        return True

    def generate_text(self, frames: torch.Tensor, lengths: torch.Tensor) -> str:
        pred_ids = self.module.generate(
            frames, lengths, self.tokenizer, self.args.max_generation_length, self.template_parts
        )
        return self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)[0]

    def score_and_update(self, examples: list[tuple[int, str, str]], val_loss: float) -> tuple[str, float, bool]:
        hits = sum(int(pred.strip() == ref.strip()) for _, pred, ref in examples)
        exact = hits / len(examples) if examples else float("nan")
        bleu = -1.0
        metric_str = f"val_bleu=-1.00 val_exact_match={exact:.4f}"
        if examples:
            m = _compute_zh_metrics([p for _, p, _ in examples], [r for _, _, r in examples])
            bleu = m["b4"]
            metric_str = f"val_b1={m['b1']:.2f} val_b2={m['b2']:.2f} val_b3={m['b3']:.2f} val_b4={m['b4']:.2f} val_rouge_l={m['rouge_l']:.2f} val_exact_match={exact:.4f}"
        improved = val_loss < self.best_val
        if improved:
            self.best_val = val_loss
        return metric_str, bleu, improved

    def checkpoint_state(self, *, epoch: int, batch_in_epoch: int, epoch_complete: bool, global_step: int, val_loss: float, metric: float) -> dict:
        state = {
            "projector": self.module.projector.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": global_step,
            "processed_samples": self.processed_samples,
            "world": self.env.world,
            "epoch": epoch,
            "batch_in_epoch": [batch_in_epoch] * self.env.world,
            "epoch_complete": epoch_complete,
            "val_loss": val_loss,
            "val_bleu": metric,
            "best_val": self.best_val,
            "args": vars(self.args),
        }
        if self.unfreeze_video:
            state["video_encoder"] = self.module.video_encoder.state_dict()
        if self.use_qwen_lora:
            state["qwen_lora"] = {k: v.detach().cpu() for k, v in self.module.qwen.state_dict().items() if "lora_" in k}
        return state

    def lr_log_str(self) -> str:
        lrs = self.scheduler.get_last_lr()
        return " ".join(f"lr_{name}={lr:.2e}" for name, lr in zip(self._lr_names, lrs))

    def lr_scalars(self) -> dict[str, float]:
        lrs = self.scheduler.get_last_lr()
        return {f"lr/{name}": lr for name, lr in zip(self._lr_names, lrs)}

    def summary_str(self) -> str:
        parts = []
        lr_parts = []
        if self.unfreeze_video:
            parts.append("video_encoder(dino_lora+temporal+sign_emb+trans_encoder)")
            lr_parts.append(f"lr_video={self.args.lr_video}")
        parts.append("projector")
        lr_parts.append(f"lr_projector={self.args.lr_projector}")
        if self.use_qwen_lora:
            parts.append(f"qwen_lora(r={self.args.qwen_lora_r},a={self.args.qwen_lora_alpha})")
            lr_parts.append(f"lr_qwen={self.args.lr_qwen}")
        trainable = ",".join(parts)
        lr_info = " ".join(lr_parts)
        init_proj = f" init_projector={self.args.init_projector}" if self.args.init_projector else ""
        return (
            f"backend=qwen qwen={self.args.qwen_model} hidden={self.module.qwen.config.hidden_size} "
            f"trainable={trainable} {lr_info}{init_proj} "
            f"pct_start={self.args.pct_start} total_samples={self.total_samples}"
        )


# =============================================================================
# CLI & Unified Training / Evaluation Engine
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--backend", choices=("mbart", "qwen"), default="mbart")
    known, _ = pre.parse_known_args(argv)
    is_mbart = known.backend == "mbart"

    p = argparse.ArgumentParser(description="Video-to-text sign language translation fine-tuning")
    p.add_argument("--backend", choices=("mbart", "qwen"), default="mbart")
    p.add_argument("--init-from", required=True, help="CLIP checkpoint for initializing video_encoder (and text_decoder)")
    p.add_argument("--resume", default=None, help="translation checkpoint to resume (restarts data with a fresh shuffle)")
    p.add_argument("--out", default=str(ROOT / ("checkpoints/mbart_video_translation" if is_mbart else "checkpoints/finetune")))
    p.add_argument("--manifest", default=None)
    p.add_argument("--sentence-mappings", default=str(ROOT.parent / "preprocessed_bc"))
    p.add_argument("--normal-skeleton", default=str(ROOT / "normal_skeleton.json"))
    p.add_argument("--video-root", default=str(ROOT.parent))
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20 if is_mbart else 100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=80, help="videos per GPU")
    p.add_argument("--max-frames", type=int, default=256)
    p.add_argument("--max-text-length", type=int, default=512 if is_mbart else 0)
    p.add_argument("--lr-projector", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01 if is_mbart else 1e-3)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--amp-bf16", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--generation-samples", type=int, default=10  if is_mbart else 8)
    p.add_argument("--max-generation-length", type=int, default=128)
    p.add_argument("--max-steps", "--max-optimizer-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--max-train-samples", type=int, default=0, help="optional cap on training samples for fast ablations (0 = all)")
    p.add_argument("--varying-eval-seed", action="store_true", help="vary val subset seed by global_step instead of keeping a fixed val subset")
    p.add_argument("--tb-dir", default=None, help="TensorBoard log directory (defaults to runs/<out_name>)")
    p.add_argument("--no-tb", action="store_true", help="disable TensorBoard SummaryWriter")

    if is_mbart:
        p.add_argument("--lr-video", type=float, default=1e-4)
        p.add_argument("--lr-decoder", type=float, default=5e-5)
        p.add_argument("--label-smoothing", type=float, default=0.1)
        p.add_argument("--decoder-word-dropout", type=float, default=0.0, help="probability of replacing decoder input tokens (t>=1) with <mask> during training")
        p.add_argument("--freeze-decoder-epochs", type=int, default=0, help="freeze mBART text_decoder weights for the first N epochs")
        p.add_argument("--freeze-video-encoder", action="store_true", help="freeze the entire VideoEncoder (incl. sign_emb) and train TextDecoder only")
        p.add_argument("--frame-chunk", type=int, default=256, help="frames per DINOv2 checkpoint chunk")
        p.add_argument("--word-bce-only", action="store_true", help="train VideoEncoder + ContentWordAuxHead with BCE only (skip TextDecoder forward/backward)")
        p.add_argument("--word-bce-weight", type=float, default=0.0, help="weight for Dual-Softmax content-word BCE loss on VideoEncoder memory (0 = disabled)")
        p.add_argument("--word-bce-vocab-size", type=int, default=3000, help="top-K content words for Dual-Softmax head")
        p.add_argument("--word-bce-pos-weight", type=float, default=15.0, help="unused legacy pos-weight arg kept for checkpoint buffer compatibility")
        p.add_argument("--word-bce-freeze-head", action="store_true", help="keep mBART-initialized word prototypes frozen in ContentWordAuxHead")
        p.add_argument("--word-bce-dual-softmax", action="store_true", help="Dual-Softmax E_j = sum_i softmax_T(S/tau_T) * softmax_U(S/tau_U) (always enabled)")
        p.add_argument("--word-bce-tau-t", type=float, default=0.1, help="time temperature tau_T for --word-bce-dual-softmax")
        p.add_argument("--word-bce-tau-u", type=float, default=0.1, help="unit/word temperature tau_U for --word-bce-dual-softmax")
        p.add_argument("--word-bce-tie-decoder-emb", action="store_true", help="dynamically gather word prototypes from live text_decoder.lm_head.weight (with gradients) every step")
        p.add_argument("--word-bce-single-char-file", default=None, help="optional newline-separated whitelist of standalone single-char Chinese signs to include in ContentWordAuxHead")
        p.add_argument("--text-ae-from", default=None, help="load mBART text_encoder from checkpoint (e.g. clip1207_sign_emb/best.pt) and train decoupled video->word_aux + text->text_encoder->text_decoder")
        p.add_argument("--warmup-steps", type=int, default=500)
        p.add_argument("--min-lr-ratio", type=float, default=0.1)
        p.add_argument("--val-samples", type=int, default=1000)
    else:
        p.add_argument("--qwen-model", default=str(ROOT / "models/Qwen2.5-3B-Instruct"))
        p.add_argument("--gradient-checkpointing", action="store_true")
        p.add_argument("--max-val-steps", type=int, default=0)
        p.add_argument("--pct-start", type=float, default=0.05)
        p.add_argument("--unfreeze-video", action="store_true", help="unfreeze DINOv2 LoRA + temporal + sign_emb + trans_encoder")
        p.add_argument("--lr-video", type=float, default=1e-5)
        p.add_argument("--frame-chunk", type=int, default=512, help="frames per DINOv2 checkpoint chunk when --unfreeze-video is set")
        p.add_argument("--init-projector", default=None, help="optional Qwen checkpoint to warm-start VideoProjector")
        p.add_argument("--qwen-lora", action="store_true", help="attach LoRA adapters to Qwen attention and MLP layers")
        p.add_argument("--qwen-lora-r", type=int, default=8)
        p.add_argument("--qwen-lora-alpha", type=int, default=16)
        p.add_argument("--qwen-lora-dropout", type=float, default=0.05)
        p.add_argument("--lr-qwen", type=float, default=1e-5)
    return p.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.max_frames < 1 or args.log_every < 1:
        raise ValueError("--batch-size, --max-frames, and --log-every must be positive")
    if args.max_text_length < 0 or args.eval_every < 0 or args.max_steps < 0:
        raise ValueError("--max-text-length, --eval-every, and --max-steps must be nonnegative")
    if args.backend == "mbart":
        if args.warmup_steps < 0 or not (0.0 <= args.min_lr_ratio <= 1.0):
            raise ValueError("--warmup-steps must be nonnegative and --min-lr-ratio in [0, 1]")
        if not (0.0 <= args.label_smoothing < 1.0):
            raise ValueError("--label-smoothing must be in [0, 1)")
        if not (0.0 <= args.decoder_word_dropout < 1.0):
            raise ValueError("--decoder-word-dropout must be in [0, 1)")
        if args.freeze_decoder_epochs < 0:
            raise ValueError("--freeze-decoder-epochs must be nonnegative")
        if args.word_bce_weight < 0.0 or args.word_bce_vocab_size < 1 or args.word_bce_pos_weight <= 0.0:
            raise ValueError("--word-bce-weight must be >= 0, --word-bce-vocab-size >= 1, --word-bce-pos-weight > 0")
    else:
        if args.max_val_steps < 0:
            raise ValueError("--max-val-steps must be nonnegative")
        if not (0.0 < args.pct_start < 1.0):
            raise ValueError("--pct-start must be in (0, 1)")
        if args.max_text_length and args.max_text_length < 40:
            raise ValueError("--max-text-length must leave room for the Qwen chat template")


def evaluate(
    *,
    backend: MBartBackend | QwenBackend,
    val_ds: VideoTextDataset,
    val_rows: list[dict],
    args: argparse.Namespace,
    env: DistEnv,
    output: Path,
    epoch: int,
    batch_in_epoch: int,
    epoch_complete: bool,
    global_step: int,
    writer=None,
) -> None:
    backend.set_eval_mode()
    loss_sum = token_count = sample_count = 0.0
    local_predictions = []
    use_amp = args.amp_bf16 and env.device.type == "cuda"
    eval_seed = (args.seed + global_step) if getattr(args, "varying_eval_seed", False) else args.seed
    eval_rng = random.Random(eval_seed)
    val_limit = getattr(args, "val_samples", 0)
    if val_limit and val_limit < len(val_ds):
        val_selected = eval_rng.sample(range(len(val_ds)), val_limit)
    else:
        val_selected = list(range(len(val_ds)))
        eval_rng.shuffle(val_selected)
    val_loader_kwargs: dict = {
        "batch_size": 1,
        "sampler": val_selected[env.rank :: env.world],
        "num_workers": args.workers,
        "collate_fn": collate_video_text,
        "pin_memory": (env.device.type == "cuda"),
    }
    if args.workers > 0:
        val_loader_kwargs["prefetch_factor"] = 1
    val_loader = DataLoader(val_ds, **val_loader_kwargs)
    word_bce_only = bool(getattr(backend, "word_bce_only", False))
    has_word_bce = bool(getattr(backend, "has_word_bce", False))
    wbce_sum = 0.0
    local_word_ranks: list[int] = []
    max_val_steps = getattr(args, "max_val_steps", 0)
    pool = val_selected[: max_val_steps * env.world] if max_val_steps else val_selected
    skip_gen = word_bce_only or (getattr(backend.module, "text_encoder", None) is not None)
    gen_count = 0 if skip_gen else max(0, min(args.generation_samples, len(pool)))
    generation_indices = set(eval_rng.sample(pool, gen_count)) if gen_count else set()

    with torch.no_grad():
        for frames, lengths, indices, valid in val_loader:
            if not bool(valid.all()):
                continue
            frames = frames.to(env.device, dtype=torch.bfloat16, non_blocking=True) if (use_amp and frames.dtype != torch.uint8) else frames.to(env.device, non_blocking=True)
            lengths = lengths.to(env.device, non_blocking=True)
            with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, tokens = backend.compute_loss(frames, lengths, val_rows, indices, eval_mode=True)
            loss_sum += float(loss) * tokens
            token_count += tokens
            sample_count += len(indices)
            if has_word_bce and getattr(backend.module, "word_aux", None) is not None:
                wbce_sum += float(getattr(backend.module, "last_word_bce", 0.0)) * len(indices)
                local_word_ranks.extend(getattr(backend.module.word_aux, "last_ranks", []))
            if indices[0] in generation_indices:
                with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred_text = backend.generate_text(frames, lengths)
                local_predictions.append((indices[0], pred_text, row_text(val_rows[indices[0]])))
            if max_val_steps and sample_count >= max_val_steps:
                break

    totals = torch.tensor([loss_sum, token_count, sample_count, wbce_sum], device=env.device, dtype=torch.float64)
    if env.distributed:
        dist.all_reduce(totals)
    total_loss, total_tokens, total_samples, total_wbce = totals.tolist()
    if total_tokens <= 0:
        raise RuntimeError("Validation produced no usable target tokens")
    val_loss = total_loss / total_tokens
    val_wbce = total_wbce / max(1.0, total_samples) if has_word_bce else -1.0

    gathered = [None] * env.world
    gathered_ranks = [None] * env.world
    if env.distributed:
        dist.all_gather_object(gathered, local_predictions)
        if has_word_bce:
            dist.all_gather_object(gathered_ranks, local_word_ranks)
    else:
        gathered[0] = local_predictions
        gathered_ranks[0] = local_word_ranks

    if env.is_main:
        examples = sorted(item for part in gathered for item in part)
        metric_str, metric_val, improved = backend.score_and_update(examples, val_loss)
        word_rank_str = ""
        med_rank = r10 = -1.0
        if has_word_bce:
            all_ranks = [r for part in gathered_ranks if part for r in part]
            if all_ranks:
                arr = np.asarray(all_ranks, dtype=np.float64)
                med_rank = float(np.median(arr))
                r10 = float((arr <= 10).mean() * 100.0)
                word_rank_str = f" val_word_bce={val_wbce:.4f} val_med_rank={med_rank:.1f} val_r10={r10:.2f}%"
            else:
                word_rank_str = f" val_word_bce={val_wbce:.4f}"
        print(
            f"epoch={epoch} step={global_step} val_loss={val_loss:.4f} {metric_str}{word_rank_str} "
            f"val_count={int(total_samples)} val_tokens={int(total_tokens)} "
            f"generated={len(examples)} eval_seed={eval_seed}",
            flush=True,
        )
        if writer is not None:
            writer.add_scalar("val/loss", val_loss, global_step)
            if metric_val >= 0:
                writer.add_scalar("val/bleu", metric_val, global_step)
            if has_word_bce:
                writer.add_scalar("val/word_bce", val_wbce, global_step)
            if med_rank >= 0:
                writer.add_scalar("val/word_med_rank", med_rank, global_step)
                writer.add_scalar("val/word_r10", r10, global_step)
            writer.flush()
        for index, pred, ref in (eval_rng.sample(examples, min(10, len(examples))) if examples else []):
            print(f"sample={index} REF: {ref}\nsample={index} PRED: {pred}", flush=True)
        state = backend.checkpoint_state(
            epoch=epoch, batch_in_epoch=batch_in_epoch, epoch_complete=epoch_complete,
            global_step=global_step, val_loss=val_loss, metric=metric_val,
        )
        save_checkpoint(state, output / "last.pt")
        if improved:
            save_checkpoint(state, output / "best.pt")

    if env.distributed:
        dist.barrier()
    backend.set_train_mode()


def train(args: argparse.Namespace) -> None:
    _validate_args(args)
    env = init_distributed(args.seed)
    try:
        data_mod.VIDEO_DIR = args.video_root
        train_rows, val_rows, data_source = load_dataset_splits(args)
        if args.max_train_samples and args.max_train_samples < len(train_rows):
            sub_rng = random.Random(args.seed)
            train_rows = sub_rng.sample(train_rows, args.max_train_samples)
            data_source = f"{data_source}:sub{len(train_rows)}"
        train_ds = VideoTextDataset(train_rows, args.max_frames, augment=True)
        val_ds = VideoTextDataset(val_rows, args.max_frames, augment=False)
        steps_per_epoch = ceil(ceil(len(train_ds) / env.world) / args.batch_size)

        default_mbart = str(ROOT / "models/mbart_small_text")
        if str(args.init_from).lower() == "scratch":
            clip = {}
            visual_dim, mbart_path, new_sign_keys = 1024, default_mbart, []
            video = VideoEncoder(
                out_dim=visual_dim, head_type="linear", temporal_module="conv",
                conv_type=2, global_layers=3, visual_encoder=mbart_path,
                dino_local_files_only=True, sign_proj=True,
            )
        else:
            clip = torch.load(args.init_from, map_location="cpu", weights_only=False, mmap=True)
            video, visual_dim, mbart_path, new_sign_keys = build_video_encoder_from_clip(
                clip, default_mbart=default_mbart, force_sign_proj=(args.backend == "mbart")
            )
        if new_sign_keys and env.is_main:
            print(f"init_sign_emb: randomly initialized {len(new_sign_keys)} tensors {new_sign_keys}", flush=True)
        if args.backend == "mbart":
            backend: MBartBackend | QwenBackend = MBartBackend(args, env, video, clip, mbart_path, steps_per_epoch, train_rows=train_rows)
        else:
            backend = QwenBackend(args, env, video, visual_dim, steps_per_epoch)
        del clip

        start_epoch, global_step = backend.load_checkpoint(args.resume) if args.resume else (0, 0)
        shuffle_seed = args.seed + global_step
        train_sampler = DistributedSampler(
            train_ds, num_replicas=env.world, rank=env.rank, shuffle=True, seed=shuffle_seed
        )

        output = Path(args.out)
        writer = None
        if env.is_main:
            output.mkdir(parents=True, exist_ok=True)
            if not args.no_tb:
                from torch.utils.tensorboard import SummaryWriter

                tb_dir = Path(args.tb_dir) if args.tb_dir else (ROOT / "runs" / output.name)
                tb_dir.mkdir(parents=True, exist_ok=True)
                writer = SummaryWriter(log_dir=str(tb_dir))
            print(
                f"translation train={len(train_rows)} val={len(val_rows)} source={data_source} "
                f"init={args.init_from} world={env.world} batch_size_per_gpu={args.batch_size} "
                f"start_step={global_step} start_epoch={start_epoch} shuffle_seed={shuffle_seed} "
                f"{backend.summary_str()}" + (f" tb_dir={writer.log_dir}" if writer is not None else ""),
                flush=True,
            )
        if env.distributed:
            dist.barrier()

        use_amp = args.amp_bf16 and env.device.type == "cuda"
        evaluated_step = -1

        train_loader_kwargs: dict = {
            "batch_size": args.batch_size,
            "sampler": train_sampler,
            "num_workers": args.workers,
            "collate_fn": collate_video_text,
            "pin_memory": (env.device.type == "cuda"),
            "persistent_workers": (args.workers > 0),
        }
        if args.workers > 0:
            train_loader_kwargs["prefetch_factor"] = 1
        train_loader = DataLoader(train_ds, **train_loader_kwargs)

        for epoch in range(start_epoch, args.epochs):
            if args.max_steps and global_step >= args.max_steps:
                break
            if hasattr(backend, "set_epoch"):
                backend.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
            backend.set_train_mode()
            running_loss = running_tokens = running_seq2seq = running_wbce = running_steps = 0.0
            current_batch = 0

            for batch_index, (frames, lengths, indices, valid) in enumerate(train_loader):
                current_batch = batch_index + 1
                filtered = filter_valid_batch(indices, valid, env, min_valid=1)
                if filtered is None:
                    if env.is_main:
                        print(f"skip_too_few_valid epoch={epoch} step={global_step} batch={current_batch}", file=sys.stderr, flush=True)
                    continue
                valid_indices, invalid_total = filtered
                if env.is_main and invalid_total > 0:
                    print(f"masked_invalid_samples epoch={epoch} step={global_step} batch={current_batch} invalid={invalid_total}", file=sys.stderr, flush=True)

                frames = frames.to(env.device, dtype=torch.bfloat16, non_blocking=True) if (use_amp and frames.dtype != torch.uint8) else frames.to(env.device, non_blocking=True)
                lengths = lengths.to(env.device, non_blocking=True)

                backend.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss, tokens = backend.compute_loss(frames, lengths, train_rows, valid_indices)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step} rank={env.rank} sample_indices={valid_indices}")

                if not backend.backward_and_step(loss, tokens, len(indices), global_step, epoch, current_batch, valid_indices, lengths):
                    continue
                global_step += 1
                running_loss += float(loss.detach()) * tokens
                running_tokens += tokens
                if getattr(backend, "has_word_bce", False):
                    running_seq2seq += backend.module.last_seq2seq_loss * tokens
                    running_wbce += backend.module.last_word_bce
                    running_steps += 1.0

                if global_step % args.log_every == 0:
                    stats = torch.tensor(
                        [running_loss, running_tokens, running_seq2seq, running_wbce, running_steps],
                        device=env.device,
                        dtype=torch.float64,
                    )
                    if env.distributed:
                        dist.all_reduce(stats)
                    if env.is_main:
                        mean_loss = float(stats[0] / max(1.0, stats[1].item()))
                        gpu_gib = gpu_reserved_gib(env.device)
                        aux_str = ""
                        if getattr(backend, "has_word_bce", False):
                            mean_seq2seq = float(stats[2] / max(1.0, stats[1].item()))
                            mean_wbce = float(stats[3] / max(1.0, stats[4].item()))
                            aux_str = f" seq2seq={mean_seq2seq:.4f} word_bce={mean_wbce:.4f}"
                        print(
                            f"epoch={epoch} step={global_step} train_loss={mean_loss:.4f}{aux_str} "
                            f"{backend.lr_log_str()} gpu_reserved_gib={gpu_gib:.2f}",
                            flush=True,
                        )
                        if writer is not None:
                            writer.add_scalar("train/loss", mean_loss, global_step)
                            if getattr(backend, "has_word_bce", False):
                                writer.add_scalar("train/seq2seq_loss", mean_seq2seq, global_step)
                                writer.add_scalar("train/word_bce", mean_wbce, global_step)
                            for tag, val in backend.lr_scalars().items():
                                writer.add_scalar(tag, val, global_step)
                            writer.add_scalar("sys/gpu_reserved_gib", gpu_gib, global_step)
                    running_loss = running_tokens = running_seq2seq = running_wbce = running_steps = 0.0

                if args.eval_every and global_step % args.eval_every == 0:
                    evaluate(
                        backend=backend, val_ds=val_ds, val_rows=val_rows,
                        args=args, env=env, output=output, epoch=epoch, batch_in_epoch=current_batch,
                        epoch_complete=False, global_step=global_step, writer=writer,
                    )
                    evaluated_step = global_step

                if args.max_steps and global_step >= args.max_steps:
                    break

            interrupted = bool(args.max_steps and global_step >= args.max_steps)
            if evaluated_step != global_step:
                evaluate(
                    backend=backend, val_ds=val_ds, val_rows=val_rows,
                    args=args, env=env, output=output, epoch=epoch,
                    batch_in_epoch=current_batch if interrupted else 0,
                    epoch_complete=not interrupted, global_step=global_step, writer=writer,
                )
                evaluated_step = global_step
            elif env.is_main:
                batch_mark = current_batch if interrupted else 0
                if args.backend == "qwen":
                    batch_mark = [batch_mark] * env.world
                update_checkpoint_epoch_end(output / "last.pt", epoch, batch_mark, not interrupted)

            if env.distributed:
                dist.barrier()
            if interrupted:
                break
    finally:
        if "writer" in locals() and writer is not None:
            writer.close()
        if env.distributed:
            dist.destroy_process_group()


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
