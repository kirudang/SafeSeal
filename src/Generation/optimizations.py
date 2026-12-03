#!/usr/bin/env python3
"""
Benchmark / equivalence check for SafeSeal MLM mask-only projection and BERTScore path.

Compares baseline (full-sequence lm_head) vs optimized (mask-position-only lm_head)
on the same inputs, model weights, and watermark parameters.

Usage (on a GPU machine with deps installed):
  python optimizations.py --data /path/to/data.json --num_docs 3
"""
import os
import argparse
import json
import time
from collections import defaultdict

import torch
from transformers import RobertaTokenizer, RobertaForMaskedLM

from utils_final import (
    extract_document_targets,
    document_mlm_inference,
    process_document,
    apply_replacements_by_char,
    reset_inference_stats,
    INFERENCE_STATS,
    analyze_document,
    nlp,
    _build_mlm_input_text,
    _encode_mlm_sequence,
    _bucket_by_length,
    _pad_batch,
    _run_mlm_forward_full,
    _run_mlm_forward_mask_only,
)


def _peak_gpu_mb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def _reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def verify_mask_only_logits(lm_model, tokenizer, texts, top_k=15, mlm_batch_size=32, max_length=512):
    """
    Compare full-forward mask logits vs mask-only lm_head on identical batches.
    Returns max abs logit diff and Top-K agreement rate.
    """
    max_abs_diff = 0.0
    total = 0
    ordered_agree_n = 0
    set_agree_n = 0

    for text in texts:
        targets = extract_document_targets(text)
        encoded = []
        for t in targets:
            inp, _ctx = _build_mlm_input_text(t, tokenizer, text, 400, 'sentence')
            ids, mask_pos = _encode_mlm_sequence(inp, tokenizer, max_length=max_length)
            if ids is None:
                continue
            encoded.append({'input_ids': ids, 'mask_pos': mask_pos, 'target': t, 'context': _ctx})

        for batch_items in _bucket_by_length(encoded, mlm_batch_size):
            padded, attn, mask_pos, metas = _pad_batch(batch_items, tokenizer, max_length)
            if not padded:
                continue

            full = _run_mlm_forward_full(lm_model, padded, attn)
            device = full.device
            b = torch.arange(full.size(0), device=device)
            m = torch.tensor(mask_pos, dtype=torch.long, device=device)
            full_mask = full[b, m].float()

            opt = _run_mlm_forward_mask_only(lm_model, padded, attn, mask_pos).float()

            # Cast both to fp32 for comparison (autocast may use fp16)
            diff = (full_mask - opt).abs().max().item()
            max_abs_diff = max(max_abs_diff, diff)

            full_topk = torch.topk(full_mask, k=min(top_k, full_mask.size(-1)), dim=-1).indices
            opt_topk = torch.topk(opt, k=min(top_k, opt.size(-1)), dim=-1).indices
            ordered_agree_n += int((full_topk == opt_topk).all(dim=-1).sum().item())
            for i in range(full_topk.size(0)):
                total += 1
                if set(full_topk[i].tolist()) == set(opt_topk[i].tolist()):
                    set_agree_n += 1

    return {
        'max_abs_logit_diff': max_abs_diff,
        'topk_ordered_agreement': ordered_agree_n / max(total, 1),
        'topk_set_agreement': set_agree_n / max(total, 1),
        'num_sequences_compared': total,
    }


def run_mode(texts, tokenizer, lm_model, args, use_mask_only):
    """Run watermark construction; return outputs + timing/stats."""
    reset_inference_stats()
    _reset_peak()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    outputs = []
    t_total0 = time.time()
    for text in texts:
        reps, sampling, word_count = process_document(
            text, tokenizer, lm_model,
            args.top_k, args.threshold, args.secret_key,
            args.m, args.c, args.h, args.alpha,
            batch_size=args.mlm_batch_size,
            max_length=args.max_length,
            similarity_context_mode='sentence',
            mlm_batch_size=args.mlm_batch_size,
            similarity_batch_size=args.similarity_batch_size,
            use_mask_only_lm_head=use_mask_only,
        )
        wm = apply_replacements_by_char(text, reps) if reps else text
        outputs.append({
            'watermarked': wm,
            'replacements': reps,
            'sampling': sampling,
            'word_count': word_count,
            'density': len(reps) / max(word_count, 1),
            'n_replacements': len(reps),
        })

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_s = time.time() - t_total0
    peak_mb = _peak_gpu_mb()

    stats = dict(INFERENCE_STATS)
    stats.update({
        'total_time_s': total_s,
        'peak_gpu_mb': peak_mb,
        'use_mask_only': use_mask_only,
    })
    return outputs, stats


def _entity_spans(text):
    doc = nlp(text)
    return {(ent.start_char, ent.end_char, ent.label_, ent.text) for ent in doc.ents}


def entity_preservation(originals, watermarked_list):
    """Fraction of original NER spans still present (same text+label+offsets or text+label)."""
    rates = []
    for orig, wm in zip(originals, watermarked_list):
        orig_ents = _entity_spans(orig)
        wm_ents_text = {(e[2], e[3]) for e in _entity_spans(wm)}
        if not orig_ents:
            rates.append(1.0)
            continue
        kept = sum(1 for e in orig_ents if (e[2], e[3]) in wm_ents_text)
        rates.append(kept / len(orig_ents))
    return sum(rates) / max(len(rates), 1)


def compare_outputs(base_outs, opt_outs, originals=None):
    """Candidate / watermark agreement between baseline and optimized runs."""
    n = len(base_outs)
    exact_wm = sum(1 for a, b in zip(base_outs, opt_outs) if a['watermarked'] == b['watermarked'])
    dens_diffs = [abs(a['density'] - b['density']) for a, b in zip(base_outs, opt_outs)]

    # Per-target alternative agreement from sampling_results
    cand_jaccard = []
    sim_abs_diffs = []
    for a, b in zip(base_outs, opt_outs):
        a_map = {(s.get('char_start'), s.get('word')): s for s in a['sampling']}
        b_map = {(s.get('char_start'), s.get('word')): s for s in b['sampling']}
        keys = set(a_map) | set(b_map)
        for k in keys:
            sa, sb = a_map.get(k), b_map.get(k)
            if sa is None or sb is None:
                cand_jaccard.append(0.0)
                continue
            set_a = set(sa.get('alternatives') or [])
            set_b = set(sb.get('alternatives') or [])
            jac = len(set_a & set_b) / max(len(set_a | set_b), 1)
            cand_jaccard.append(jac)

            sim_a = {x['word']: x['similarity'] for x in sa.get('alternatives_with_similarity') or []}
            sim_b = {x['word']: x['similarity'] for x in sb.get('alternatives_with_similarity') or []}
            for w in set(sim_a) & set(sim_b):
                sim_abs_diffs.append(abs(sim_a[w] - sim_b[w]))

    result = {
        'watermark_exact_match_rate': exact_wm / max(n, 1),
        'mean_abs_density_diff': sum(dens_diffs) / max(len(dens_diffs), 1),
        'mean_candidate_jaccard': sum(cand_jaccard) / max(len(cand_jaccard), 1) if cand_jaccard else 1.0,
        'mean_abs_similarity_diff': sum(sim_abs_diffs) / max(len(sim_abs_diffs), 1) if sim_abs_diffs else 0.0,
        'num_docs': n,
    }
    if originals is not None:
        result['entity_preservation_baseline'] = entity_preservation(
            originals, [o['watermarked'] for o in base_outs]
        )
        result['entity_preservation_optimized'] = entity_preservation(
            originals, [o['watermarked'] for o in opt_outs]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description='SafeSeal optimization benchmark')
    parser.add_argument('--data', type=str, required=True, help='JSON dataset path')
    parser.add_argument('--num_docs', type=int, default=3)
    parser.add_argument('--start', type=int, default=0, help='Start index into dataset')
    parser.add_argument('--model', type=str, default='roberta-base')
    parser.add_argument('--mlm_batch_size', type=int, default=32)
    parser.add_argument('--similarity_batch_size', type=int, default=64)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--top_k', type=int, default=15)
    parser.add_argument('--threshold', type=float, default=0.90)
    parser.add_argument('--secret_key', type=str, default='Qwen_secret_key')
    parser.add_argument('--m', type=int, default=6)
    parser.add_argument('--c', type=int, default=2)
    parser.add_argument('--h', type=int, default=4)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--logit_atol', type=float, default=1e-2,
                        help='Max abs logit diff tolerated under autocast')
    args = parser.parse_args()

    with open(args.data, 'r') as f:
        raw = json.load(f)
    texts = []
    for item in raw[args.start: args.start + args.num_docs]:
        texts.append(item.get('Original_output') or item.get('original_output') or item.get('output') or '')
    texts = [t for t in texts if t.strip()]
    if not texts:
        raise SystemExit('No non-empty documents found in the requested slice.')

    tokenizer = RobertaTokenizer.from_pretrained(args.model)
    lm_model = RobertaForMaskedLM.from_pretrained(args.model, attn_implementation='eager')
    lm_model.eval()
    if torch.cuda.is_available():
        lm_model = lm_model.cuda()
        print(f'GPU: {torch.cuda.get_device_name()}')
    else:
        print('Running on CPU')

    print('\n=== Logit / Top-K equivalence (full vs mask-only) ===')
    eq = verify_mask_only_logits(
        lm_model, tokenizer, texts,
        top_k=args.top_k, mlm_batch_size=args.mlm_batch_size, max_length=args.max_length,
    )
    print(json.dumps(eq, indent=2))
    if eq['max_abs_logit_diff'] > args.logit_atol:
        print(f"WARNING: max abs logit diff {eq['max_abs_logit_diff']:.6f} > atol {args.logit_atol}")

    print('\n=== Baseline (full lm_head) ===')
    base_outs, base_stats = run_mode(texts, tokenizer, lm_model, args, use_mask_only=False)
    print(json.dumps(base_stats, indent=2))

    print('\n=== Optimized (mask-only lm_head) ===')
    opt_outs, opt_stats = run_mode(texts, tokenizer, lm_model, args, use_mask_only=True)
    print(json.dumps(opt_stats, indent=2))

    print('\n=== Agreement / entity preservation ===')
    agreement = compare_outputs(base_outs, opt_outs, originals=texts)
    print(json.dumps(agreement, indent=2))

    print('\n=== Latency summary ===')
    def _accept_rate(stats):
        lex_in = stats.get('candidates_lexical_in') or 0
        after_pos = stats.get('candidates_after_pos') or 0
        return (after_pos / lex_in) if lex_in else None

    summary = {
        'baseline_mlm_s': base_stats['mlm_time_s'],
        'optimized_mlm_s': opt_stats['mlm_time_s'],
        'baseline_bertscore_s': base_stats['bertscore_time_s'],
        'optimized_bertscore_s': opt_stats['bertscore_time_s'],
        'baseline_nlp_preprocess_s': base_stats.get('nlp_preprocess_time_s'),
        'optimized_nlp_preprocess_s': opt_stats.get('nlp_preprocess_time_s'),
        'baseline_candidate_filter_s': base_stats.get('candidate_filter_time_s'),
        'optimized_candidate_filter_s': opt_stats.get('candidate_filter_time_s'),
        'baseline_total_s': base_stats['total_time_s'],
        'optimized_total_s': opt_stats['total_time_s'],
        'baseline_mlm_forwards': base_stats['mlm_forward_calls'],
        'optimized_mlm_forwards': opt_stats['mlm_forward_calls'],
        'baseline_bertscore_calls': base_stats['bertscore_calls'],
        'optimized_bertscore_calls': opt_stats['bertscore_calls'],
        'baseline_spacy_full_calls': base_stats.get('spacy_full_calls'),
        'optimized_spacy_full_calls': opt_stats.get('spacy_full_calls'),
        'baseline_spacy_pos_pipe_calls': base_stats.get('spacy_pos_pipe_calls'),
        'optimized_spacy_pos_pipe_calls': opt_stats.get('spacy_pos_pipe_calls'),
        'baseline_candidate_accept_rate': _accept_rate(base_stats),
        'optimized_candidate_accept_rate': _accept_rate(opt_stats),
        'baseline_mean_density': sum(o['density'] for o in base_outs) / max(len(base_outs), 1),
        'optimized_mean_density': sum(o['density'] for o in opt_outs) / max(len(opt_outs), 1),
        'baseline_peak_gpu_mb': base_stats['peak_gpu_mb'],
        'optimized_peak_gpu_mb': opt_stats['peak_gpu_mb'],
        'mlm_speedup': (base_stats['mlm_time_s'] / opt_stats['mlm_time_s'])
            if opt_stats['mlm_time_s'] > 0 else None,
        'total_speedup': (base_stats['total_time_s'] / opt_stats['total_time_s'])
            if opt_stats['total_time_s'] > 0 else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
