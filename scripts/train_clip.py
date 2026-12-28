from __future__ import annotations
import argparse, json, os, random, sys
import math
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.nn.functional import all_gather as diff_gather
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as data_mod
from dataset import (VideoTextDataset, collate_video_text,
                     load_valid_sentence_rows, sentence_token_metadata,
                     split_sentence_rows, text_inputs)
from label_norm import row_text
from text_encoder import MBartTextTower, load_mbart_encoder
from text_decoder import TextDecoder
from video_encoder import VideoEncoder
from sampler import (FixedBucketSubtitleBatchSampler, SubtitleBatchSampler,
                     build_semantic_codes)

LOG_HANDLE = None


def log(message=""):
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(str(message) + "\n")
        LOG_HANDLE.flush()
    else:
        print(message, flush=True)

def make_masked_text_ids(ids, attention_mask, tokenizer, mask_ratio):
    """Replace random non-special text tokens while preserving mBART markers."""
    if tokenizer.mask_token_id is None:
        raise ValueError("The tokenizer must define a mask token")
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError("--decoder-mask-ratio must be in (0, 1)")
    candidates = attention_mask.bool()
    for token_id in tokenizer.all_special_ids:
        candidates = candidates & ids.ne(token_id)
    selected = (torch.rand(ids.shape, device=ids.device) < mask_ratio) & candidates
    # Ensure each row with ordinary tokens has at least one masked token.
    for row in (candidates.any(dim=1) & ~selected.any(dim=1)).nonzero().flatten().tolist():
        positions = candidates[row].nonzero().flatten()
        selected[row, positions[torch.randint(len(positions), (1,), device=ids.device)]] = True
    masked_ids = ids.clone()
    masked_ids[selected] = tokenizer.mask_token_id
    return masked_ids


class Clip(nn.Module):
    def __init__(self, video_encoder, text_tower, text_decoder, temperature=.07):
        super().__init__()
        self.video_encoder = video_encoder
        self.text_tower = text_tower
        self.text_decoder = text_decoder
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1. / temperature))))

    def forward(self, frames, lengths, ids, mask, masked_ids=None, batch_size=None,
                valid_positions=None, return_features=False):
        if batch_size is None:
            batch_size = len(frames)
        if valid_positions is None:
            valid_positions = torch.arange(len(frames), device=frames.device)
        video_output = self.video_encoder(frames, lengths)
        video_valid = F.normalize(video_output[0].float(), dim=-1)
        sentence_text, _ = self.text_tower.forward_with_tokens(ids, mask)
        text_valid = F.normalize(sentence_text.float(), dim=-1)

        decoder_loss = None
        if masked_ids is not None:
            memory = self.text_tower.encoder(
                input_ids=masked_ids,
                attention_mask=mask.long(),
                return_dict=True,
            ).last_hidden_state
            labels = ids.masked_fill(~mask.bool(), -100)
            decoder_loss, _ = self.text_decoder(
                input_ids=ids,
                attention_mask=mask,
                memory=memory,
                memory_mask=mask,
                labels=labels,
                detach_memory=False,
            )

        video = video_valid.new_zeros((batch_size, video_valid.shape[-1]))
        text = text_valid.new_zeros((batch_size, text_valid.shape[-1]))
        video = video.index_copy(0, valid_positions, video_valid)
        text = text.index_copy(0, valid_positions, text_valid)
        if dist.is_available() and dist.is_initialized():
            all_video = torch.cat(diff_gather(video))
            all_text = torch.cat(diff_gather(text))
            rank = dist.get_rank()
        else:
            all_video, all_text, rank = video, text, 0
        scale = self.logit_scale.exp()
        result = (scale * video @ all_text.T, scale * text @ all_video.T, rank)
        if return_features:
            return (*result, video, text, decoder_loss)
        return (*result, decoder_loss)


def save_checkpoint(path, state):
    """Atomically save a checkpoint, recreating its parent if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def row_source(row):
   
    explicit = row.get("source") or row.get("dataset")
    if explicit:
        return str(explicit)
    path = str(row["video_filename"]).replace("\\", "/")
    parts = [part for part in path.split("/") if part]
    known = ("qilong", "HKSD", "hksl_browser_videos")
    for name in known:
        if name.casefold() in {part.casefold() for part in parts}:
            return name
    if "sign_window" in parts:
        return "preprocessed_bc/sign_window"
    return parts[-2] if len(parts) > 1 else "unknown"


def setup():
    world, rank, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    if world > 1: dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return world, rank, local, torch.device(f"cuda:{local}")


def all_valid(valid, device, world):
    ok = torch.tensor(int(bool(valid.all())), device=device)
    if world > 1: dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    return bool(ok.item())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=None,
                   help="optional JSONL override; default uses all sentence mappings filtered by normal_skeleton.json")
    p.add_argument("--hard-sample-index", default=None,
                   help="train only indexed hard samples, using their text_bucket for batching")
    p.add_argument("--weights-only", action="store_true",
                   help="load --resume model weights and start a fresh optimizer schedule")
    p.add_argument("--continue-original-schedule", action="store_true",
                   help="for hard-sample training, keep the checkpoint optimizer and original LR schedule")
    p.add_argument("--sentence-mappings", default=str(ROOT.parent / "preprocessed_bc"),
                   help="directory containing all segment_mapping_*.json files")
    p.add_argument("--normal-skeleton", default=str(ROOT / "normal_skeleton.json"))
    p.add_argument("--video-root", default=str(ROOT.parent))
    p.add_argument("--out", required=True); p.add_argument("--mbart", required=True); p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64); p.add_argument("--workers", type=int, default=2); p.add_argument("--max-frames", type=int, default=256)
    p.add_argument("--max-text-length", type=int, default=512)
    p.add_argument("--semantic-bits", type=int, default=10,
                   help=argparse.SUPPRESS)
    p.add_argument("--val-ratio", type=float, default=.05,
                   help="fraction of complete sentence videos held out for validation")
    p.add_argument("--lr-video", type=float, default=1e-4); p.add_argument("--lr-text", type=float, default=1e-5)
    p.add_argument("--fixed-lr", type=float, default=0.0,
                   help="positive value overrides the LR schedule for all optimizers")
    p.add_argument("--warmup-epochs", type=float, default=6.0)
    p.add_argument("--embed-dim", type=int, default=1024); p.add_argument("--head-type", choices=("identity", "linear"), default="linear")
    p.add_argument("--sign-proj", action="store_true",
                   help="enable GFSLT-style sign_emb (Linear -> BatchNorm1d -> ReLU) before trans_encoder")
    p.add_argument("--temporal-module", choices=("conv",), default="conv"); p.add_argument("--temperature", type=float, default=.07)
    p.add_argument("--weight-decay", type=float, default=.01); p.add_argument("--amp-bf16", action="store_true")
    p.add_argument("--no-train-augment", action="store_false", dest="train_augment"); p.set_defaults(train_augment=True)
    p.add_argument("--resume"); p.add_argument("--resume-training", action="store_true"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-file", default=None,
                   help="append logs here; defaults to <out>/train.log")
    p.add_argument("--eval-only", action="store_true",
                   help="load --resume and evaluate validation retrieval without updating weights")
    p.add_argument("--val-candidates", type=int, default=1000,
                   help="random validation candidate subset size per epoch")
    p.add_argument("--eval-every-steps", type=int, default=300,
                   help="run intermediate validation every N steps; 0 validates only at epoch end")
    p.add_argument("--log-every", type=int, default=100,
                   help="print separate contrastive and decoder losses every N train steps")
    p.add_argument("--decoder-loss-weight", type=float, default=0.1)
    p.add_argument("--decoder-mask-ratio", type=float, default=0.30)
    p.add_argument("--lr-decoder", type=float, default=1e-5)
    p.add_argument("--decoder-every-steps", type=int, default=5)
    p.add_argument("--gpus", type=int, default=1)
    return p.parse_args()


def cosine_lr_factor(step, warmup_steps, total_steps):
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) /
                            max(1, total_steps - warmup_steps)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch(model, loader, rows, tokenizer, optimizer, cfg, device, rank, world, train,
          step_callback=None, skip_steps=0, schedule_total_steps=0,
          warmup_steps=0, update_counter=None, schedule_step_offset=0,
          decoder_optimizer=None):
    model.train(train); total = count = 0.
    gathered_features = []
    interval_loss_sums = torch.zeros(5, dtype=torch.float64, device=device)
    with torch.set_grad_enabled(train):
        for step, (frames, lengths, indices, valid) in enumerate(loader, 1):
            if step <= skip_steps:
                continue
            valid_indices = [indices[i] for i, is_valid in
                             enumerate(valid.tolist()) if is_valid]
            valid = valid.to(device)
            local_valid = int(valid.sum().item())
            minimum_valid = torch.tensor(local_valid, device=device)
            if world > 1:
                dist.all_reduce(minimum_valid, op=dist.ReduceOp.MIN)
            required_valid = 2 if train else 1
            if int(minimum_valid.item()) < required_valid:
                if rank == 0:
                    print(f"skip_too_few_valid step={step} min_valid="
                          f"{int(minimum_valid.item())}", file=sys.stderr, flush=True)
                if (train and step_callback is not None and cfg.eval_every_steps > 0
                        and step % cfg.eval_every_steps == 0):
                    step_callback(step, update_counter[0],
                                  total / max(count, 1.0))
                continue
            if world > 1:
                valid_parts = [torch.empty_like(valid) for _ in range(world)]
                dist.all_gather(valid_parts, valid)
                global_valid = torch.cat(valid_parts)
            else:
                global_valid = valid
            global_valid_count = int(global_valid.sum().item())
            if rank == 0 and global_valid_count != len(global_valid):
                print(f"masked_invalid_samples step={step} "
                      f"invalid={len(global_valid)-global_valid_count}",
                      file=sys.stderr, flush=True)
            if train:
                if cfg.fixed_lr > 0:
                    for group in optimizer.param_groups:
                        group["lr"] = cfg.fixed_lr
                    if decoder_optimizer is not None:
                        for group in decoder_optimizer.param_groups:
                            group["lr"] = cfg.fixed_lr
                else:
                    if update_counter is not None:
                        lr_step = update_counter[0] + 1 - schedule_step_offset
                    else:
                        lr_step = step
                    factor = cosine_lr_factor(lr_step, warmup_steps,
                                              schedule_total_steps)
                    for group, base_lr in zip(optimizer.param_groups,
                                              (cfg.lr_video, cfg.lr_text, cfg.lr_video)):
                        group["lr"] = base_lr * factor
                    if decoder_optimizer is not None:
                        for group in decoder_optimizer.param_groups:
                            group["lr"] = cfg.lr_decoder * factor
                optimizer.zero_grad(set_to_none=True)
                if decoder_optimizer is not None:
                    decoder_optimizer.zero_grad(set_to_none=True)
            frames, lengths = frames.to(device), lengths.to(device)
            ids, mask = text_inputs(tokenizer, rows, valid_indices, device,
                                    cfg.max_text_length)
            decoder_update = train and step % cfg.decoder_every_steps == 0
            masked_ids = (make_masked_text_ids(
                ids, mask, tokenizer, cfg.decoder_mask_ratio
            ) if decoder_update else None)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp_bf16):
                vi, tv, owner, video_features, text_features, decoder_loss = model(
                    frames, lengths, ids, mask, masked_ids=masked_ids,
                    batch_size=len(indices),
                    valid_positions=valid.nonzero(as_tuple=False).flatten(),
                    return_features=True
                )
                valid_columns = global_valid.nonzero(as_tuple=False).flatten()
                local_rows = valid.nonzero(as_tuple=False).flatten()
                original_targets = (owner * len(indices)
                                    + torch.arange(len(indices), device=device))
                target_map = torch.full((len(global_valid),), -1,
                                        dtype=torch.long, device=device)
                target_map[valid_columns] = torch.arange(
                    global_valid_count, device=device)
                targets = target_map[original_targets.index_select(0, local_rows)]
                video_logits = vi.index_select(0, local_rows).index_select(1, valid_columns)
                text_logits = tv.index_select(0, local_rows).index_select(1, valid_columns)
                video_ce = F.cross_entropy(video_logits, targets, reduction="none")
                text_ce = F.cross_entropy(text_logits, targets, reduction="none")
                local_loss_sum = .5 * (video_ce.sum() + text_ce.sum())
                if train:
                    interval_loss_sums[0] += video_ce.detach().double().sum()
                    interval_loss_sums[1] += text_ce.detach().double().sum()
                    interval_loss_sums[2] += len(targets)
                clip_loss = local_loss_sum * world / global_valid_count
                loss = clip_loss
                if decoder_loss is not None:
                    local_token_count = mask.long().sum()
                    if train:
                        interval_loss_sums[3] += (
                            decoder_loss.detach().double() * local_token_count
                        )
                        interval_loss_sums[4] += local_token_count
                    global_token_count = local_token_count.detach().clone()
                    if world > 1:
                        dist.all_reduce(global_token_count)
                    # DDP averages gradients across ranks; this scaling gives
                    # an exact global token-mean denoising loss.
                    decoder_loss_global = (
                        decoder_loss * local_token_count * world
                        / global_token_count.clamp_min(1)
                    )
                    loss = loss + cfg.decoder_loss_weight * decoder_loss_global
            if train:
                loss.backward()
            else:
                gathered_features.append((
                    [indices[i] for i in local_rows.cpu().tolist()],
                    video_features[local_rows].detach().float().cpu(),
                    text_features[local_rows].detach().float().cpu(),
                ))
            total += float(local_loss_sum.detach())
            count += local_valid
            if train:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                if decoder_optimizer is not None and decoder_loss is not None:
                    decoder_optimizer.step()
                if update_counter is not None:
                    update_counter[0] += 1
            if train and cfg.log_every > 0 and step % cfg.log_every == 0:
                report = interval_loss_sums.clone()
                if world > 1:
                    dist.all_reduce(report)
                if rank == 0:
                    count_interval = max(float(report[2]), 1.0)
                    decoder_count = float(report[4])
                    video_to_text = float(report[0]) / count_interval
                    text_to_video = float(report[1]) / count_interval
                    decoder_mean = (float(report[3]) / decoder_count
                                    if decoder_count > 0 else float("nan"))
                    log(f"step={step}/{len(loader)} "
                        f"global_step={update_counter[0] if update_counter else step} "
                        f"video_to_text_loss={video_to_text:.4f} "
                        f"text_to_video_loss={text_to_video:.4f} "
                        f"decoder_loss={decoder_mean:.4f} "
                        f"train_loss={(video_to_text + text_to_video) / 2:.4f}")
                interval_loss_sums.zero_()
            if (train and step_callback is not None and cfg.eval_every_steps > 0
                    and step % cfg.eval_every_steps == 0):
                step_callback(step, update_counter[0], total / count)
    stats = torch.tensor([total, count], dtype=torch.float64, device=device)
    if world > 1: dist.all_reduce(stats)
    batch_loss = (stats[0] / stats[1].clamp_min(1)).item()
    if train:
        return batch_loss

    if world > 1:
        per_rank = [None for _ in range(world)]
        dist.all_gather_object(per_rank, gathered_features)
    else:
        per_rank = [gathered_features]
    full_metrics = torch.zeros(4, dtype=torch.float64, device=device)
    if rank == 0:
        by_index = {}
        for rank_batches in per_rank:
            for indices, videos, texts in rank_batches:
                for pos, index in enumerate(indices):
                    by_index.setdefault(index, (videos[pos], texts[pos]))
        ordered = [by_index[index] for index in sorted(by_index)]
        if ordered:
            videos = torch.stack([item[0] for item in ordered]).to(device)
            texts = torch.stack([item[1] for item in ordered]).to(device)
            scale = (model.module if world > 1 else model).logit_scale.detach().float().exp()
            logits = scale * (videos @ texts.T)
            target = torch.arange(len(ordered), device=device)
            full_metrics[:] = torch.tensor([
                .5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)).item(),
                logits.argmax(dim=1).eq(target).float().mean().item(),
                logits.T.argmax(dim=1).eq(target).float().mean().item(),
                len(ordered),
            ], dtype=torch.float64, device=device)
        else:
            full_metrics[0] = float("inf")
            log("validation_no_valid_videos")
    if world > 1:
        dist.broadcast(full_metrics, src=0)
    return batch_loss, *(x.item() for x in full_metrics)


def main():
    global LOG_HANDLE
    cfg = parse_args(); world, rank, local, device = setup(); random.seed(cfg.seed + rank); np.random.seed(cfg.seed + rank); torch.manual_seed(cfg.seed + rank)
    if cfg.resume is None and not cfg.eval_only:
        candidate = Path(cfg.out) / "last.pt"
        if candidate.exists():
            cfg.resume = str(candidate)
    if cfg.resume is not None and not cfg.eval_only and not cfg.weights_only:
        cfg.resume_training = True
    if rank == 0:
        log_path = Path(cfg.log_file) if cfg.log_file else Path(cfg.out) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        LOG_HANDLE = log_path.open("a", encoding="utf-8")
    data_mod.VIDEO_DIR = cfg.video_root
    if cfg.manifest:
        all_rows = [json.loads(line) for line in open(cfg.manifest, encoding="utf-8") if line.strip()]
        for manifest_index, row in enumerate(all_rows):
            row["_manifest_index"] = manifest_index
        rows = [row for row in all_rows
                if row.get("subtitle") or row.get("gloss") or row.get("text")]
        excluded_sentences = len(all_rows) - len(rows)
        mapping_counts = None
        data_source = "jsonl_manifest"
    else:
        rows, mapping_counts = load_valid_sentence_rows(
            cfg.sentence_mappings, cfg.normal_skeleton
        )
        excluded_sentences = 0
        data_source = "all_normal_skeleton_sentences"
    train_rows, val_rows = split_sentence_rows(rows, cfg.val_ratio, cfg.seed)
    hard_codes = None
    if cfg.hard_sample_index:
        if cfg.manifest:
            raise ValueError("--hard-sample-index uses the original sentence mappings")
        indexed = json.loads(Path(cfg.hard_sample_index).read_text(encoding="utf-8"))
        selected = indexed["samples"]
        original_train_rows = train_rows
        hard_codes = []
        train_rows = []
        for index, row in enumerate(original_train_rows):
            record = selected.get(str(index))
            if record is None:
                continue
            if (row["video_filename"] != record["video_filename"]
                    or row_text(row) != record["subtitle"]):
                raise ValueError(f"Hard sample index does not match training row {index}")
            train_rows.append(row)
            hard_codes.append(int(record["text_bucket"]))
        if len(train_rows) != len(selected):
            raise ValueError("Some indexed hard samples were not found in training rows")
        data_source = f"hard_sample_index:{cfg.hard_sample_index}"
    val_pool_rows = list(val_rows)
    if cfg.val_candidates:
        if cfg.val_candidates < 1:
            raise ValueError("--val-candidates must be nonnegative")
        if len(val_rows) > cfg.val_candidates:
            val_rng = random.Random(cfg.seed + 1)
            selected_val = sorted(
                val_rng.sample(range(len(val_rows)), cfg.val_candidates)
            )
            val_rows = [val_rows[i] for i in selected_val]
    val_sources = {}
    for row in val_rows:
        source = row_source(row)
        val_sources[source] = val_sources.get(source, 0) + 1
    tokenizer, encoder, dim = load_mbart_encoder(cfg.mbart, lora_r=0, trainable=True)
    payload = [None]
    if rank == 0:
        payload[0] = sentence_token_metadata(train_rows, tokenizer)[0]
    if world > 1:
        dist.broadcast_object_list(payload, src=0)
    lengths = payload[0]
    for index, length in enumerate(lengths):
        train_rows[index]["_text_length"] = length
    video = VideoEncoder(out_dim=cfg.embed_dim, head_type=cfg.head_type,
                         temporal_module=cfg.temporal_module, conv_type=2,
                         global_layers=3, visual_encoder=cfg.mbart,
                         sign_proj=cfg.sign_proj)
    text = MBartTextTower(encoder, d_in=dim, embed_dim=cfg.embed_dim, head_type=cfg.head_type)
    decoder = TextDecoder(cfg.mbart, init_mode="pretrained")
    if decoder.config.vocab_size != len(tokenizer):
        raise ValueError("TextDecoder vocabulary does not match the training tokenizer")
    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
    model = Clip(video, text, decoder, cfg.temperature).to(device)
    checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=False) if cfg.resume else None
    if checkpoint:
        new_sign_keys = video.load_pretrained(
            checkpoint["video_encoder"], allow_missing_sign_emb=cfg.weights_only
        )
        if new_sign_keys and rank == 0:
            log(f"warm_start_sign_emb: randomly initialized {len(new_sign_keys)} sign_emb tensors")
        text.load_state_dict(checkpoint["text_tower"])
        if checkpoint.get("text_decoder") is not None:
            decoder.load_state_dict(checkpoint["text_decoder"], strict=True)
        model.logit_scale.data.copy_(checkpoint["logit_scale"].to(device))
    if world > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local], find_unused_parameters=True
        )
    module = model.module if world > 1 else model

    optimizer = torch.optim.AdamW([{"params": module.video_encoder.parameters(), "lr": cfg.lr_video}, {"params": module.text_tower.parameters(), "lr": cfg.lr_text}, {"params": [module.logit_scale], "lr": cfg.lr_video}], weight_decay=cfg.weight_decay)
    decoder_optimizer = torch.optim.AdamW(
        module.text_decoder.parameters(), lr=cfg.lr_decoder,
        weight_decay=cfg.weight_decay,
    )
    start, best, resume_step = 0, float("inf"), 0
    if cfg.resume_training:
        if checkpoint is None: raise ValueError("--resume-training requires --resume")
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("decoder_optimizer") is not None:
            decoder_optimizer.load_state_dict(checkpoint["decoder_optimizer"])
        resume_step = 0
        saved_epoch = int(checkpoint["epoch"])
        start = (0 if cfg.continue_original_schedule else
                 saved_epoch if int(checkpoint.get("step_in_epoch", 0)) > 0
                 else saved_epoch + 1)
       
        best = (float("inf") if cfg.continue_original_schedule else
                checkpoint.get("best_val_loss") if "val_full_loss" in checkpoint
                else float("inf"))
    train_ds = VideoTextDataset(train_rows, cfg.max_frames, cfg.train_augment)
    val_ds = VideoTextDataset(val_rows, cfg.max_frames)
    if cfg.eval_only:
        tr_sampler = None
    else:
      
        if rank == 0 and hard_codes is None:
            semantic_codes = build_semantic_codes(
                module.text_tower, tokenizer, train_rows, text_inputs,
                cfg.max_text_length, cfg.embed_dim, device,
                bits=cfg.semantic_bits, seed=cfg.seed,
            )
            semantic_codes_tensor = torch.tensor(
                semantic_codes, dtype=torch.int32, device=device
            )
        elif hard_codes is None:
            semantic_codes_tensor = torch.empty(
                len(train_rows), dtype=torch.int32, device=device
            )
        if hard_codes is None:
            if world > 1:
                dist.broadcast(semantic_codes_tensor, src=0)
            semantic_codes = semantic_codes_tensor.cpu().tolist()
            sampler_class = SubtitleBatchSampler
        else:
            semantic_codes = hard_codes
            sampler_class = FixedBucketSubtitleBatchSampler
        tr_sampler = sampler_class(
            lengths, semantic_codes, per_rank_batch=cfg.batch_size,
            world_size=world, rank=rank, seed=cfg.seed,
        )
    va_sampler = DistributedSampler(val_ds, world, rank, shuffle=False) if world > 1 else None
    if cfg.eval_only:
        tr = None
    else:
        tr = DataLoader(train_ds, batch_sampler=tr_sampler,
                        num_workers=cfg.workers, collate_fn=collate_video_text)
    va = DataLoader(val_ds, batch_size=cfg.batch_size, sampler=va_sampler, num_workers=cfg.workers, collate_fn=collate_video_text)
    out = Path(cfg.out); out.mkdir(parents=True, exist_ok=True)
    if (rank == 0 and cfg.resume_training and checkpoint is not None
            and not cfg.continue_original_schedule):
        initial_best_path = out / "best.pt"
        if not initial_best_path.exists():
            save_checkpoint(initial_best_path, checkpoint)
    if rank == 0:
        src_counts = {}
        for row in train_rows:
            source = row_source(row)
            src_counts[source] = src_counts.get(source, 0) + 1
        log(
              f"train={len(train_rows)} "
              f"train_steps_per_epoch={len(tr) if tr is not None else 0} "
              f"val={len(va)} "
              f"total_train_steps={cfg.epochs * len(tr) if tr is not None else 0} "
              f"sampler={type(tr_sampler).__name__}")
        
    if cfg.eval_only:
        vbl, vl, vr1, vt1, vcount = epoch(
            model, va, val_rows, tokenizer, optimizer, cfg, device, rank, world, False
        )
        if rank == 0:
            log(f"eval_only val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} "
                  f"val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} "
                  f"val_candidates={int(vcount)}")
        if world > 1:
            dist.destroy_process_group()
        return
    if cfg.eval_every_steps < 0:
        raise ValueError("--eval-every-steps must be nonnegative")
    if cfg.log_every < 0:
        raise ValueError("--log-every must be nonnegative")
    if cfg.fixed_lr < 0:
        raise ValueError("--fixed-lr must be nonnegative")
    if cfg.decoder_every_steps < 1:
        raise ValueError("--decoder-every-steps must be at least 1")
    if cfg.warmup_epochs < 0 or cfg.warmup_epochs >= cfg.epochs:
        raise ValueError("--warmup-epochs must be nonnegative and less than --epochs")
    schedule_total_steps = cfg.epochs * len(tr)
    warmup_steps = round(cfg.warmup_epochs * len(tr))
    if cfg.resume_training and checkpoint and "schedule_total_steps" in checkpoint:
        schedule_total_steps = int(checkpoint["schedule_total_steps"])
        warmup_steps = int(checkpoint["warmup_steps"])
    elif cfg.continue_original_schedule:
        if not cfg.hard_sample_index or checkpoint is None:
            raise ValueError("--continue-original-schedule requires --hard-sample-index and --resume")
        original = checkpoint["args"]
        original_steps = len(original_train_rows) // (
            int(original["batch_size"]) * int(original["gpus"]))
        schedule_total_steps = int(original["epochs"]) * original_steps
        warmup_steps = round(float(original["warmup_epochs"]) * original_steps)
    global_step = (int(checkpoint.get("global_step", start * len(tr)))
                   if (cfg.resume_training or cfg.weights_only) and checkpoint else 0)
    schedule_step_offset = (
        global_step if cfg.weights_only else
        int(checkpoint.get("schedule_step_offset", 0))
        if cfg.resume_training and checkpoint else 0
    )
    if rank == 0:
        log(f"stage_start_global_step={global_step} "
            f"schedule_step_offset={schedule_step_offset} "
            f"schedule_total_steps={schedule_total_steps} warmup_steps={warmup_steps} "
            f"fixed_lr={cfg.fixed_lr}")
    for e in range(start, cfg.epochs):
        if cfg.val_candidates and len(val_pool_rows) > cfg.val_candidates:
            val_rng = random.Random(cfg.seed + 1000 + e)
            selected_val = sorted(val_rng.sample(
                range(len(val_pool_rows)), cfg.val_candidates))
            val_rows = [val_pool_rows[i] for i in selected_val]
            val_ds = VideoTextDataset(val_rows, cfg.max_frames)
            va_sampler = (DistributedSampler(
                val_ds, world, rank, shuffle=False
            ) if world > 1 else None)
            va = DataLoader(
                val_ds, batch_size=cfg.batch_size, sampler=va_sampler,
                shuffle=False, num_workers=cfg.workers, collate_fn=collate_video_text,
            )
            if rank == 0:
                log(f"val_epoch={e} val_candidates={len(val_rows)} "
                      f"val_seed={cfg.seed + 1000 + e}")
        if hasattr(tr_sampler, "set_epoch"):
            tr_sampler.set_epoch(e)
        skip_steps = resume_step if e == start else 0
        update_counter = [global_step]

        def evaluate_on_step(loader_step, step_number, running_train_loss):
            nonlocal best
            vbl, vl, vr1, vt1, vcount = epoch(
                model, va, val_rows, tokenizer, optimizer, cfg, device,
                rank, world, False,
            )
            if rank == 0:
                improved = vl < best
                best = min(best, vl)
                state = {"video_encoder": module.video_encoder.state_dict(),
                         "text_tower": module.text_tower.state_dict(),
                         "text_decoder": module.text_decoder.state_dict(),
                         "decoder_optimizer": decoder_optimizer.state_dict(),
                         "logit_scale": module.logit_scale.detach().cpu(),
                         "optimizer": optimizer.state_dict(), "epoch": e,
                         "step_in_epoch": loader_step,
                         "global_step": step_number,
                         "schedule_step_offset": schedule_step_offset,
                         "schedule_total_steps": schedule_total_steps,
                         "warmup_steps": warmup_steps,
                         "val_loss": vl, "val_full_loss": vl, "val_batch_loss": vbl,
                         "val_R@1": vr1, "val_text_R@1": vt1,
                         "val_R@1_candidates": int(vcount),
                         "best_val_loss": best, "args": vars(cfg),
                         "train_loss": running_train_loss}
                save_checkpoint(out / "last.pt", state)
                if improved:
                    save_checkpoint(out / "best.pt", state)
                log(f"epoch_step={loader_step}/{len(tr)} "
                      f"global_step={step_number} train_loss={running_train_loss:.4f} "
                      f"val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} "
                      f"val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} "
                      f"val_R@1_candidates={int(vcount)} saved={'best' if improved else 'last'}")
            else:
                best = min(best, vl)
            model.train(True)

        tl = epoch(
            model, tr, train_rows, tokenizer, optimizer, cfg, device, rank, world,
            True, step_callback=evaluate_on_step, skip_steps=skip_steps,
            schedule_total_steps=schedule_total_steps, warmup_steps=warmup_steps,
            update_counter=update_counter,
            schedule_step_offset=schedule_step_offset,
            decoder_optimizer=decoder_optimizer,
        )
        global_step = update_counter[0]
        resume_step = 0
        vbl, vl, vr1, vt1, vcount = epoch(model, va, val_rows, tokenizer, optimizer, cfg, device, rank, world, False)
        if rank == 0:
            state = {"video_encoder": module.video_encoder.state_dict(), "text_tower": module.text_tower.state_dict(), "text_decoder": module.text_decoder.state_dict(), "decoder_optimizer": decoder_optimizer.state_dict(), "optimizer": optimizer.state_dict(), "logit_scale": module.logit_scale.detach().cpu(), "epoch": e, "step_in_epoch": 0, "global_step": global_step, "schedule_step_offset": schedule_step_offset, "schedule_total_steps": schedule_total_steps, "warmup_steps": warmup_steps, "val_loss": vl, "val_full_loss": vl, "val_batch_loss": vbl, "val_R@1": vr1, "val_text_R@1": vt1, "val_R@1_candidates": int(vcount), "best_val_loss": min(best, vl), "args": vars(cfg), "train_loss": tl}
            save_checkpoint(out / "last.pt", state); log(f"epoch={e} train_loss={tl:.4f} val_batch_loss={vbl:.4f} val_full_loss={vl:.4f} val_R@1={vr1:.4f} val_text_R@1={vt1:.4f} val_R@1_candidates={int(vcount)}")
            if vl < best: best = vl; save_checkpoint(out / "best.pt", state); log("saved best")
    if world > 1: dist.destroy_process_group()


if __name__ == "__main__": main()
