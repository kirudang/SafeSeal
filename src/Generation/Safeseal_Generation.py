import os
# Ensure the HF_HOME environment variable points to your desired cache location
os.environ["HF_TOKEN"] = "Your HF Token Here"
cache_dir = 'Your Cache Directory Here'
import json
from transformers import RobertaTokenizer, RobertaForMaskedLM, AutoTokenizer, AutoModelForMaskedLM
import torch
import argparse
import time
from utils_final import (
    process_document,
    apply_replacements_by_char,
    nlp,  # shared spaCy pipeline — do not spacy.load() again here
)

sampling_results = []

def apply_replacements(sentence, replacements):
    """
    Legacy sentence-level apply: replacements are (position, target, replacement)
    using spaCy token indices within the sentence.
    """
    # Legacy helper only; main path uses char-offset replacements (no re-NLP).
    doc = nlp(sentence)
    tokens = [token.text_with_ws for token in doc]

    for position, target, replacement in replacements:
        if position < len(tokens) and tokens[position].strip() == target:
            tokens[position] = replacement + (" " if tokens[position].endswith(" ") else "")

    return "".join(tokens)

def process_text_with_whole_context(
    text, tokenizer, lm_model, Top_K, threshold, secret_key, m, c, h, alpha, output_name,
    batch_size=32, max_length=512, similarity_context_mode='sentence',
    mlm_batch_size=None, similarity_batch_size=None, use_mask_only_lm_head=True,
):
    """
    Document-level watermarking: one shared spaCy Doc pass, length-bucketed MLM,
    lexical + contextual POS filter, one BERTScore pass. Char-offset replacements.
    """
    replacements, sampling_results_doc, total_words = process_document(
        text,
        tokenizer,
        lm_model,
        Top_K,
        threshold,
        secret_key,
        m,
        c,
        h,
        alpha,
        batch_size=batch_size,
        max_length=max_length,
        similarity_context_mode=similarity_context_mode,
        mlm_batch_size=mlm_batch_size,
        similarity_batch_size=similarity_batch_size,
        use_mask_only_lm_head=use_mask_only_lm_head,
    )

    sampling_results.extend(sampling_results_doc)

    if replacements:
        final_text = apply_replacements_by_char(text, replacements)
        total_randomized_words = len(replacements)
    else:
        final_text = text
        total_randomized_words = 0

    return final_text, total_randomized_words, total_words, sampling_results_doc


def append_sampling_results_jsonl(output_name, new_records):
    """Append sampling records to JSONL (O(new) I/O, not O(total))."""
    if not new_records:
        return
    path = f"{output_name}_Randomization.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_sampling_results_checkpoint(output_name):
    """Occasional full JSON snapshot for convenience (not every document)."""
    with open(f"{output_name}_Randomization.json", "w", encoding="utf-8") as f:
        json.dump(sampling_results, f, indent=2)


def _resolve_torch_dtype(name: str):
    name = (name or "fp32").lower()
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def load_mlm_model(model_name: str, attn_implementation: str, dtype_name: str, compile_model: bool):
    """Load MLM with selectable attention impl / dtype; optionally torch.compile."""
    torch_dtype = _resolve_torch_dtype(dtype_name)
    load_kwargs = {"attn_implementation": attn_implementation}
    # dtype only applied when not fp32 to keep eager baseline comparable
    if torch_dtype != torch.float32:
        load_kwargs["torch_dtype"] = torch_dtype

    try:
        if model_name == "roberta-base":
            tokenizer = RobertaTokenizer.from_pretrained(model_name)
            lm_model = RobertaForMaskedLM.from_pretrained(model_name, **load_kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            lm_model = AutoModelForMaskedLM.from_pretrained(model_name, **load_kwargs)
    except Exception as e:
        # Fall back to eager if sdpa/flash unavailable
        print(f"Warning: failed to load with attn={attn_implementation} ({e}); retrying eager")
        load_kwargs["attn_implementation"] = "eager"
        if model_name == "roberta-base":
            tokenizer = RobertaTokenizer.from_pretrained(model_name)
            lm_model = RobertaForMaskedLM.from_pretrained(model_name, **load_kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            lm_model = AutoModelForMaskedLM.from_pretrained(model_name, **load_kwargs)

    tokenizer.model_max_length = 512
    tokenizer.max_len = 512
    if hasattr(lm_model.config, "max_position_embeddings"):
        lm_model.config.max_position_embeddings = 512

    lm_model.eval()
    if torch.cuda.is_available():
        lm_model = lm_model.cuda()
        if torch_dtype == torch.float16:
            lm_model = lm_model.half()
        elif torch_dtype == torch.bfloat16 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            lm_model = lm_model.to(dtype=torch.bfloat16)
        print(f"Model loaded on GPU: {torch.cuda.get_device_name()} "
              f"(attn={getattr(lm_model.config, '_attn_implementation', attn_implementation)}, dtype={dtype_name})")
    else:
        print(f"Model loaded on CPU (attn={attn_implementation}, dtype={dtype_name})")

    if compile_model:
        try:
            lm_model = torch.compile(lm_model)
            print("torch.compile() enabled for MLM")
        except Exception as e:
            print(f"Warning: torch.compile failed ({e}); continuing without compile")

    return tokenizer, lm_model


def main(args):
    start_time_all = time.time()
    torch.cuda.empty_cache()

    if args.mlm_batch_size is None:
        args.mlm_batch_size = args.batch_size

    tokenizer, lm_model = load_mlm_model(
        args.model, args.attn_implementation, args.dtype, args.compile_model
    )

    N_start = 0
    N_end = 1000
    generated_data = []
    input_counter = 0
    saving_freq = args.checkpoint_every
    sampling_checkpoint_every = args.sampling_checkpoint_every
    Top_K = args.top_k
    threshold = args.threshold
    secret_key = args.secret_key
    m = args.m
    c = args.c
    h = args.h
    alpha = args.alpha
    data_model = args.data_model
    output_name = (
        f"{args.split}_{data_model}_WHOLE_CONTEXT_BERTScore_threshold_{threshold}"
        f"_KEY_{secret_key}_m{m}_c{c}_h{h}_alpha{alpha}_{N_start}_{N_end}"
    )

    # Fresh JSONL for this run
    jsonl_path = f"{output_name}_Randomization.jsonl"
    if os.path.isfile(jsonl_path):
        os.remove(jsonl_path)

    with open(args.data, "r") as f:
        data = json.load(f)
        data = [
            {"Input": item["input"], "Original_output": item["Original_output"]}
            for item in data[N_start:N_end]
        ]

    print(f"Starting document-level batched processing with {len(data)} items")
    print(f"Similarity context mode: {args.similarity_context}")
    print(f"mlm_batch_size={args.mlm_batch_size}, similarity_batch_size={args.similarity_batch_size}")
    print(f"mask_only_lm_head={not args.disable_mask_only_lm_head}")
    print(f"attn={args.attn_implementation}, dtype={args.dtype}, compile={args.compile_model}")
    print(f"Sampling I/O: append JSONL each doc; full JSON checkpoint every {sampling_checkpoint_every}")

    io_time_s = 0.0

    for i, item in enumerate(data):
        start_time = time.time()
        print(f"Processing item {i+1} / {N_end - N_start}")
        text = item["Original_output"]
        query = item["Input"]
        final_text, total_randomized_words, total_words, sampling_doc = process_text_with_whole_context(
            text, tokenizer, lm_model, Top_K, threshold, secret_key, m, c, h, alpha, output_name,
            batch_size=args.mlm_batch_size,
            max_length=args.max_length,
            similarity_context_mode=args.similarity_context,
            mlm_batch_size=args.mlm_batch_size,
            similarity_batch_size=args.similarity_batch_size,
            use_mask_only_lm_head=not args.disable_mask_only_lm_head,
        )
        end_time = time.time()
        time_elapsed = end_time - start_time

        data_dict = {
            "input": query,
            "Original_output": text,
            "Watermarked_output": final_text,
            "Total_randomized_words": total_randomized_words,
            "Total_words": total_words,
            "time": time_elapsed,
        }
        generated_data.append(data_dict)
        input_counter += 1

        # Incremental sampling I/O (excluded from per-doc watermark timer above)
        io_t0 = time.time()
        append_sampling_results_jsonl(output_name, sampling_doc)
        if input_counter % sampling_checkpoint_every == 0:
            save_sampling_results_checkpoint(output_name)
        io_time_s += time.time() - io_t0

        if input_counter % saving_freq == 0:
            prev = output_name + "_" + str(input_counter - saving_freq) + ".json"
            if os.path.isfile(prev):
                os.remove(prev)
            with open(output_name + "_" + str(input_counter) + ".json", "w") as json_file:
                json.dump(generated_data, json_file, indent=4)

    # Final sampling snapshot
    io_t0 = time.time()
    save_sampling_results_checkpoint(output_name)
    io_time_s += time.time() - io_t0

    end_time_all = time.time()
    time_elapsed_all = end_time_all - start_time_all
    print(f"Total time elapsed: {time_elapsed_all} seconds")
    print(f"Total I/O (sampling JSONL/checkpoints): {io_time_s:.2f} seconds")
    print(f"Total time per data: {time_elapsed_all / len(generated_data)} seconds")
    print(f"Watermark-only avg (excludes sampling I/O): "
          f"{(time_elapsed_all - io_time_s) / len(generated_data):.4f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whole Context Watermark Generation")
    ### Data input
    parser.add_argument("--data", default="Your/Data/Path.json", type=str)
    parser.add_argument("--data_model", default="Llama2", type=str, choices=["Llama2", "Llama3", "Misrtal", "DeepSeek", "Qwen", "Gemma"])
    parser.add_argument("--split", default="Test", type=str, choices=["Test", "Train"])
    ### Candidate generation
    parser.add_argument("--model", default="roberta-base", type=str)
    parser.add_argument("--max_length", default=512, type=int)
    parser.add_argument("--batch_size", default=64, type=int, help="Deprecated alias for --mlm_batch_size")
    parser.add_argument("--mlm_batch_size", default=64, type=int)
    parser.add_argument("--similarity_batch_size", default=64, type=int)
    parser.add_argument("--top_k", default=10, type=int)
    parser.add_argument("--threshold", default=0.95, type=float)
    parser.add_argument("--similarity_context", default="sentence", type=str, choices=["whole", "sentence"])
    parser.add_argument("--disable_mask_only_lm_head", action="store_true")
    ### GPU inference knobs (benchmark one change at a time)
    parser.add_argument("--attn_implementation", default="sdpa", type=str,
                        choices=["eager", "sdpa", "flash_attention_2"],
                        help="Preferred: sdpa; use eager as baseline")
    parser.add_argument("--dtype", default="fp32", type=str, choices=["fp32", "fp16", "bf16"],
                        help="Benchmark fp16/bf16 separately from attention changes")
    parser.add_argument("--compile_model", action="store_true",
                        help="Optional torch.compile after batching is stable")
    ### I/O
    parser.add_argument("--checkpoint_every", default=20, type=int, help="Watermark JSON checkpoint frequency")
    parser.add_argument("--sampling_checkpoint_every", default=100, type=int,
                        help="Full sampling JSON snapshot frequency (JSONL appends every doc)")
    ### Sampling
    parser.add_argument("--secret_key", default="Adaptive_key_v1", type=str)
    parser.add_argument("--m", default=6, type=int)
    parser.add_argument("--c", default=2, type=int)
    parser.add_argument("--h", default=4, type=int)
    parser.add_argument("--alpha", default=1.0, type=float)

    main(parser.parse_args())
