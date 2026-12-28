"""Offline batched beam-search evaluation for mBART video-to-text checkpoints.

Supports single-GPU (`python eval_mbart.py ...`) and multi-GPU (`torchrun --standalone
--nproc_per_node=N eval_mbart.py ...`), and evaluates one or more checkpoints on the
exact same fixed validation subset.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, MBartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as data_mod
from dataset import VideoTextDataset, collate_video_text
from label_norm import row_text
from text_decoder import TextDecoder
from train_video_translation import (
    SAFE_SDPA_BACKENDS,
    VideoMBartTranslator,
    init_distributed,
    load_dataset_splits,
)
from video_encoder import VideoEncoder


# =============================================================================
# Metrics (pure-Python zh char BLEU-1..4 + ROUGE-L, plus sacrebleu if installed)
# =============================================================================


def _char_tokens(text: str) -> list[str]:
    return [ch for ch in text if not ch.isspace()]


def corpus_char_bleu(preds: list[str], refs: list[str], max_n: int = 4) -> dict[str, float]:
    clipped = [0] * max_n
    totals = [0] * max_n
    pred_len = 0
    ref_len = 0
    for pred, ref in zip(preds, refs):
        p_toks = _char_tokens(pred)
        r_toks = _char_tokens(ref)
        pred_len += len(p_toks)
        ref_len += len(r_toks)
        for n in range(1, max_n + 1):
            p_ngrams = Counter(tuple(p_toks[i : i + n]) for i in range(len(p_toks) - n + 1))
            r_ngrams = Counter(tuple(r_toks[i : i + n]) for i in range(len(r_toks) - n + 1))
            clipped[n - 1] += sum((p_ngrams & r_ngrams).values())
            totals[n - 1] += sum(p_ngrams.values())

    if pred_len == 0:
        return {f"bleu{n}": 0.0 for n in range(1, max_n + 1)}
    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / max(1, pred_len))
    precisions = [clipped[i] / totals[i] if totals[i] > 0 else 0.0 for i in range(max_n)]
    out: dict[str, float] = {}
    for n in range(1, max_n + 1):
        if any(p <= 0.0 for p in precisions[:n]):
            out[f"bleu{n}"] = 0.0
        else:
            geo = math.exp(sum(math.log(p) for p in precisions[:n]) / n)
            out[f"bleu{n}"] = 100.0 * bp * geo
    return out


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ch_a in a:
        curr = [0] * (len(b) + 1)
        for j, ch_b in enumerate(b, 1):
            if ch_a == ch_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def corpus_rouge_l(preds: list[str], refs: list[str]) -> float:
    scores = []
    for pred, ref in zip(preds, refs):
        p_toks = _char_tokens(pred)
        r_toks = _char_tokens(ref)
        if not p_toks or not r_toks:
            scores.append(0.0)
            continue
        lcs = _lcs_length(p_toks, r_toks)
        if lcs == 0:
            scores.append(0.0)
            continue
        prec = lcs / len(p_toks)
        rec = lcs / len(r_toks)
        scores.append(2.0 * prec * rec / (prec + rec))
    return 100.0 * (sum(scores) / max(1, len(scores)))


def compute_metrics(preds: list[str], refs: list[str]) -> dict[str, float]:
    metrics = corpus_char_bleu(preds, refs, max_n=4)
    metrics["rouge_l"] = corpus_rouge_l(preds, refs)
    try:
        import sacrebleu

        metrics["sacrebleu_zh"] = sacrebleu.corpus_bleu(preds, [refs], tokenize="zh").score
    except ImportError:
        pass
    return metrics


# =============================================================================
# Model Loading & Evaluation
# =============================================================================


def resolve_mbart_path(ckpt_args: dict, override: str | None) -> str:
    if override:
        return override
    init_from = ckpt_args.get("init_from")
    if init_from:
        init_path = Path(init_from)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        if init_path.exists():
            clip = torch.load(init_path, map_location="cpu", weights_only=False, mmap=True)
            mbart_path = clip.get("args", {}).get("mbart")
            if mbart_path:
                return mbart_path
    return str(ROOT / "models/mbart_small_text")


def build_translator_for_eval(
    ckpt: dict, mbart_path: str, device: torch.device
) -> tuple[VideoMBartTranslator, MBartForConditionalGeneration, AutoTokenizer]:
    saved_video = ckpt["video_encoder"]
    has_sign_emb = any(k.startswith("sign_emb.") for k in saved_video)
    head_type = "linear" if any(k.startswith("head.weight") for k in saved_video) else "identity"
    video = VideoEncoder(
        out_dim=1024,
        head_type=head_type,
        temporal_module="conv",
        conv_type=2,
        global_layers=3,
        visual_encoder=mbart_path,
        dino_local_files_only=True,
        sign_proj=has_sign_emb,
    )
    video.load_state_dict(saved_video, strict=True)

    decoder = TextDecoder(mbart_path, init_mode="pretrained")
    ckpt_args = ckpt.get("args", {})
    win_sigma = float(ckpt_args.get("cross_attn_window_sigma", 0.0))
    win_radius = float(ckpt_args.get("cross_attn_window_radius", 0.0))
    if win_sigma > 0.0:
        decoder.enable_cross_attn_window(win_sigma, win_radius)
    decoder.load_state_dict(ckpt["text_decoder"], strict=True)

    translator = VideoMBartTranslator(video, decoder).to(device).eval()

    # Wrap the trained decoder into MBartForConditionalGeneration to use native batched beam search.
    hf_mbart = MBartForConditionalGeneration.from_pretrained(mbart_path, local_files_only=True)
    hf_mbart.model.decoder = translator.text_decoder.text_decoder
    hf_mbart.lm_head = translator.text_decoder.lm_head
    hf_mbart.final_logits_bias = translator.text_decoder.final_logits_bias
    hf_mbart.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(mbart_path, src_lang="zh_CN", local_files_only=True)
    return translator, hf_mbart, tokenizer


def evaluate_checkpoint(
    ckpt_path: Path,
    args: argparse.Namespace,
    env,
    val_ds: VideoTextDataset,
    val_rows: list[dict],
    val_indices: list[int],
) -> None:
    t0 = time.time()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    ckpt_args = ckpt.get("args", {})
    mbart_path = resolve_mbart_path(ckpt_args, args.mbart_path)
    max_text_length = int(ckpt_args.get("max_text_length", 512))

    translator, hf_mbart, tokenizer = build_translator_for_eval(ckpt, mbart_path, env.device)
    start_id = tokenizer.lang_code_to_id["zh_CN"]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    use_amp = args.amp_bf16 and env.device.type == "cuda"
    shard = val_indices[env.rank :: env.world]
    loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        sampler=shard,
        num_workers=args.workers,
        collate_fn=collate_video_text,
        pin_memory=(env.device.type == "cuda"),
    )

    loss_sum = 0.0
    token_count = 0
    local_results: list[tuple[int, str, str]] = []
    processed = 0

    with torch.no_grad():
        for step, (frames, lengths, indices, valid) in enumerate(loader, 1):
            valid_mask = valid.bool()
            if not bool(valid_mask.any()):
                continue
            if not bool(valid_mask.all()):
                frames = frames[valid_mask]
                lengths = lengths[valid_mask]
                indices = [idx for idx, ok in zip(indices, valid_mask.tolist()) if ok]

            frames = frames.to(env.device, non_blocking=True)
            lengths = lengths.to(env.device, non_blocking=True)
            ids, text_mask = data_mod.text_inputs(tokenizer, val_rows, indices, env.device, max_text_length)

            with torch.autocast(device_type=env.device.type, dtype=torch.bfloat16, enabled=use_amp):
                with sdpa_kernel(SAFE_SDPA_BACKENDS):
                    memory, memory_mask = translator.video_memory(frames, lengths)
                    labels = ids.masked_fill(~text_mask.bool(), -100)
                    loss, _ = translator.text_decoder(
                        input_ids=ids,
                        attention_mask=text_mask,
                        memory=memory,
                        memory_mask=memory_mask,
                        labels=labels,
                        detach_memory=False,
                        label_smoothing=0.0,
                    )
                    gen_ids = hf_mbart.generate(
                        encoder_outputs=BaseModelOutput(last_hidden_state=memory),
                        attention_mask=memory_mask,
                        decoder_start_token_id=start_id,
                        eos_token_id=eos_id,
                        pad_token_id=pad_id,
                        max_new_tokens=args.max_new_tokens,
                        num_beams=args.num_beams,
                        repetition_penalty=args.repetition_penalty,
                        no_repeat_ngram_size=args.no_repeat_ngram_size,
                        length_penalty=args.length_penalty,
                        early_stopping=(args.num_beams > 1),
                    )

            tokens = int(text_mask.sum())
            loss_sum += float(loss) * tokens
            token_count += tokens
            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for idx, pred in zip(indices, preds):
                local_results.append((int(idx), pred.strip(), row_text(val_rows[idx]).strip()))
            processed += len(indices)

            if env.is_main and (step % max(1, args.log_every) == 0 or step == len(loader)):
                elapsed = time.time() - t0
                print(
                    f"[{ckpt_path.name}] rank0 progress {processed}/{len(shard)} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

    totals = torch.tensor([loss_sum, float(token_count)], device=env.device, dtype=torch.float64)
    if env.distributed:
        dist.all_reduce(totals)
    total_loss, total_tokens = totals.tolist()
    val_loss = total_loss / max(1.0, total_tokens)

    gathered: list[list[tuple[int, str, str]] | None] = [None] * env.world
    if env.distributed:
        dist.all_gather_object(gathered, local_results)
    else:
        gathered[0] = local_results

    if env.is_main:
        all_results = sorted(item for part in gathered if part for item in part)
        preds_all = [p for _, p, _ in all_results]
        refs_all = [r for _, _, r in all_results]
        metrics = compute_metrics(preds_all, refs_all)
        elapsed = time.time() - t0
        metric_str = " ".join(f"{k}={v:.2f}" for k, v in metrics.items())
        print(
            f"\n=== RESULT {ckpt_path} ===\n"
            f"ckpt_epoch={ckpt.get('epoch')} ckpt_step={ckpt.get('global_step')} "
            f"samples={len(all_results)} tokens={int(total_tokens)} "
            f"beams={args.num_beams} rep_pen={args.repetition_penalty} "
            f"no_repeat_ngram={args.no_repeat_ngram_size} len_pen={args.length_penalty} "
            f"time={elapsed:.1f}s\n"
            f"val_loss={val_loss:.4f} {metric_str}",
            flush=True,
        )
        for idx, pred, ref in all_results[: args.print_samples]:
            print(f"sample={idx}\n  REF : {ref}\n  PRED: {pred}", flush=True)

        if args.save_preds_dir:
            out_dir = Path(args.save_preds_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"{ckpt_path.parent.name}_{ckpt_path.stem}_b{args.num_beams}.jsonl"
            with open(out_file, "w", encoding="utf-8") as f:
                for idx, pred, ref in all_results:
                    f.write(json.dumps({"index": idx, "ref": ref, "pred": pred}, ensure_ascii=False) + "\n")
            print(f"saved predictions to {out_file}", flush=True)

    if env.distributed:
        dist.barrier()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline beam-search evaluation for mBART SLT checkpoints.")
    p.add_argument("--checkpoints", nargs="+", required=True, help="One or more checkpoint .pt files.")
    p.add_argument("--num-samples", type=int, default=1000, help="Fixed val samples (0 = full val set).")
    p.add_argument("--eval-seed", type=int, default=42, help="Seed for selecting the fixed val subset.")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size per GPU.")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers per GPU.")
    p.add_argument("--num-beams", type=int, default=5, help="Beam size (1 = greedy).")
    p.add_argument("--repetition-penalty", type=float, default=1.2)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--length-penalty", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--mbart-path", type=str, default=None, help="Optional override for mBART model dir.")
    p.add_argument("--amp-bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--print-samples", type=int, default=20)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-preds-dir", type=str, default=None, help="Directory to dump jsonl predictions.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    env = init_distributed(args.eval_seed)
    try:
        first_ckpt = torch.load(args.checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
        ckpt_args = first_ckpt.get("args", {})
        del first_ckpt

        data_args = SimpleNamespace(
            manifest=ckpt_args.get("manifest"),
            sentence_mappings=ckpt_args.get("sentence_mappings"),
            normal_skeleton=ckpt_args.get("normal_skeleton"),
            val_ratio=float(ckpt_args.get("val_ratio", 0.05)),
            seed=int(ckpt_args.get("seed", 42)),
        )
        data_mod.VIDEO_DIR = ckpt_args.get("video_root", str(ROOT.parent))
        _, val_rows, data_source = load_dataset_splits(data_args)
        max_frames = int(ckpt_args.get("max_frames", 256))
        val_ds = VideoTextDataset(val_rows, max_frames, augment=False)

        rng = random.Random(args.eval_seed)
        if args.num_samples and args.num_samples < len(val_ds):
            val_indices = sorted(rng.sample(range(len(val_ds)), args.num_samples))
        else:
            val_indices = list(range(len(val_ds)))

        if env.is_main:
            print(
                f"eval_mbart source={data_source} total_val={len(val_ds)} "
                f"selected={len(val_indices)} eval_seed={args.eval_seed} world={env.world}",
                flush=True,
            )

        for ckpt_str in args.checkpoints:
            evaluate_checkpoint(Path(ckpt_str), args, env, val_ds, val_rows, val_indices)
    finally:
        if env.distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
