
# SafeSeal Watermark
## Requirements
To facilitate the setup, we recommend creating a separate environment and installing the necessary packages from `safeseal.yml`. The simulations were conducted on Python version 3.9.20, using NVIDIA A100 GPU with PyTorch (torch 2.5.1) and CUDA 12.
```bash
conda env create --file safeseal.yml
```
## I. SafeSeal Watermarking
All code related to our paper is located in the `src/` folder, and a sample text in json file in `data/` folder. Instructions are as below: 

### 1. Apply Watermark to the Original Text
Folder `Generation/` contains the code for watermark generation:

- `Safeseal_Generation.py` — main watermarking entrypoint
- `utils_final.py` — document-level candidate generation and BERTScore filtering
- `randomization.py` — tournament sampling
- `optimizations.py` — optional latency / equivalence checks (mask-only LM head vs full forward)

Generation is optimized for lower latency via a shared spaCy pass, length-bucketed MLM batches, a persistent BERTScorer, mask-position-only `lm_head` projection, and incremental sampling I/O (JSONL append + periodic JSON checkpoints).

To apply the watermark to the original non-watermarked text, run `Safeseal_Generation.py`.

**First, set up the environment variables in the script:**
- `os.environ["HF_TOKEN"]` = 'Your_HuggingFace_Token' # Hugging Face token for model access
- `cache_dir` = 'Your/Cache/Directory' # Directory for model caching

**Then run the script with the following command-line arguments:**

**Data input parameters:**
- `--data`: Path to input JSON file. The JSON file should contain a list of dictionaries with `input` and `Original_output` fields.
- `--data_model`: Dataset model name (choices: 'Llama2', 'Llama3', 'Misrtal', 'DeepSeek', 'Qwen', 'Gemma'; default: 'Llama2')
- `--split`: Dataset split (choices: 'Test', 'Train'; default: 'Test')

By default the script processes items `[0:1000]` (`N_start` / `N_end` are set in `main()`).

**Note**: The dataset should be in the following format:
```json
[
    {
        "input": "Original input query",
        "Original_output": "Original non-watermarked text"
    }
]
```

**Hyperparameters for candidate generation:**
- `--model`: Model for Masked LM to produce alternatives (default: 'roberta-base')
- `--max_length`: Maximum sequence length (default: 512)
- `--mlm_batch_size`: Batch size for MLM inference (default: 64; `--batch_size` is a deprecated alias)
- `--similarity_batch_size`: Batch size for BERTScore scoring (default: 64)
- `--top_k`: Top alternatives to consider (default: 10)
- `--threshold`: Threshold for BERTScore similarity (default: 0.95)
- `--similarity_context`: Use whole document context or only target sentence for BERTScore (choices: 'whole', 'sentence'; default: 'sentence')
- `--disable_mask_only_lm_head`: Disable the optimized mask-only LM head path (full-sequence `lm_head` baseline)

**GPU / inference knobs:**
- `--attn_implementation`: Attention backend (choices: 'eager', 'sdpa', 'flash_attention_2'; default: 'sdpa')
- `--dtype`: Model dtype (choices: 'fp32', 'fp16', 'bf16'; default: 'fp32')
- `--compile_model`: Enable `torch.compile` for the MLM (optional)

**I/O parameters:**
- `--checkpoint_every`: Watermark JSON checkpoint frequency (default: 20)
- `--sampling_checkpoint_every`: Full sampling JSON snapshot frequency (default: 100; JSONL appends every document)

**Sampling parameters:**
- `--secret_key`: Secret key for randomization (default: 'Adaptive_key_v1')
- `--m`: Number of tournament rounds (default: 6)
- `--c`: Number of competitors per match (default: 2)
- `--h`: Context size - number of left tokens to consider (default: 4)
- `--alpha`: Temperature scaling factor for softmax (default: 1.0)

**Example:**
```bash
cd src/Generation
python Safeseal_Generation.py \
  --data ../../data/Llama_no_wm.json \
  --data_model Llama2 \
  --split Test \
  --mlm_batch_size 64 \
  --similarity_batch_size 64 \
  --top_k 10 \
  --threshold 0.95 \
  --secret_key Adaptive_key_v1 \
  --m 6 --c 2 --h 4 --alpha 1.0
```

**Output format:**
The script generates a JSON file with the following structure for each item:
- `input`: Original input query
- `Original_output`: Original non-watermarked text
- `Watermarked_output`: Watermarked text
- `Total_randomized_words`: Number of words that were randomized
- `Total_words`: Total number of words in the text
- `time`: Processing time for this item

The output file is automatically saved with a name following the pattern: `{split}_{data_model}_WHOLE_CONTEXT_BERTScore_threshold_{threshold}_KEY_{secret_key}_m{m}_c{c}_h{h}_alpha{alpha}_{N_start}_{N_end}.json`

**Note**: The mechanism uses BERTScore as the similarity metric for candidate selection. Sampling traces are appended to `{output}_Randomization.jsonl` each document, with occasional full snapshots as `{output}_Randomization.json`.

Optional: run `python optimizations.py --data /path/to/data.json --num_docs 3` to compare the optimized mask-only LM head path against the full-forward baseline.


### 2. Watermark Detection
Folder `Detection/` contains the code for watermark detection. The watermark detection process is divided into three phases: dataset preparation, training the watermark detector, and inference.

#### Phase 1: Prepare Dataset (`1.dataset.py`)

This script creates JSONL datasets from multiple files with different keys and labels for training and testing the detector.

**First, set up the environment variables in the script:**
- Update the file paths in the `create_jsonl_from_file_specs()` calls to point to your watermarked and clean text files.

**The script expects input files with the following structure:**
- For watermarked text: JSON files with `Watermarked_output` field
- For clean text: JSON files with `output_only` field

**Each file specification in the script should contain:**
- `path`: Path to the input file (JSON array or JSONL)
- `text_field`: Field name to read text from (e.g., "Watermarked_output" or "output_only")
- `key`: Secret key string to attach to rows from this file (e.g., "Adaptive_key_v1")
- `label`: 1 for watermarked text with correct key, 0 for clean text or watermarked text with wrong key
- `num`: Optional limit on number of rows to read from this file


The script will generate:
- Training dataset: `data/Train_Main_llama2_sentence_added_Mistral_2types.jsonl`
- Test dataset: `data/Test_Main_llama2_sentence_added_Mistral_2types.jsonl`
Each line in the JSONL file contains: `{"text": "...", "key": "key_string", "label": 0/1}`

#### Phase 2: Train the Watermark Detector (`2.training.py`)

To train the watermark detector, run the `2.training.py` script.

**First, set up the environment variables in the script:**
- `os.environ["HF_TOKEN"]` = 'Your_HuggingFace_Token'
- `cache_dir` = 'Your/Cache/Directory'

**Command-line arguments:**

**Data parameters:**
- `--train`: Path to training JSONL file (default: "Train_Main_llama2_varying_0.92.jsonl")
- `--val`: Path to validation/test JSONL file (default: "Test_Main_llama2_varying_0.92.jsonl")

**Model parameters:**
- `--key_mode`: Key encoding mode (choices: "hash_mlp", "direct", default: "hash_mlp")
- `--model_name`: Backbone model name (default: "roberta-large")
- `--ffn_layer_idx`: Which transformer layer FFN to reuse for Hash-MLP (default: 12, 10-14 recommended for large models)

**Training hyperparameters:**
- `--max_length`: Maximum sequence length (default: 512)
- `--batch_size`: Batch size (default: 16)
- `--epochs`: Number of training epochs (default: 15)
- `--lr`: Learning rate (default: 5e-6)
- `--seed`: Random seed (default: 123)
- `--train_backbone`: Whether to train the backbone (default: True)
- `--lam_contrastive`: Weight for InfoNCE text↔key loss (default: 0.15, set to 0 to disable)
- `--on_the_fly_wrong_key_negs`: Add wrong key negatives on the fly (default: True)
- `--wrong_key_ratio`: Ratio of wrong key negatives to add (default: 0.5)

**Output parameters:**
- `--save`: Model checkpoint filename (default: "detector.pt")
- `--output_dir`: Base output directory (default: "trained_models_Main_llama2_varying_0.92")

**Output:**
The script saves:
- Model checkpoint: `{output_dir}/detector.pt`
- Training metrics: `{output_dir}/detector_metrics.json`
- Training plots: `{output_dir}/detector_metrics.png`

#### Phase 3: Detect Watermark (`3.inference.py`)

To detect watermarks in text, run the `3.inference.py` script.

**First, set up the environment variables in the script:**
- `os.environ["HF_TOKEN"]` = 'Your_HuggingFace_Token'
- `cache_dir` = 'Your/Cache/Directory'

**Command-line arguments:**

**Required parameters:**
- `--ckpt`: Path to detector checkpoint file (default: "trained_models_Main_llama2_sentence_added_Mistral_DeepSeek_universal_3keys/detector.pt")
- `--input`: Input test dataset file in JSON or JSONL format (default: "Test_Main_llama2_varying_0.92.jsonl")
- `--text-field`: Field name in input containing the text (choices: "Original_output", "Watermarked_output", "Watermarked_summary", "paraphrased_response", "summary", default: "Watermarked_output")
- `--key`: Secret key string for detection (default: "Your Key")
- `--out`: Output CSV path for predictions (default: "Your Output CSV path")


**Output format:**
The script generates a CSV file with the following columns:
- `idx`: Index of the sample
- `pred`: Prediction (1 for watermarked, 0 for non-watermarked)
- `prob`: Probability score (0-1)

**Note:** Watermarked text will be returned as 1 and non-watermarked text as 0.

## II. Other Watermark Implementation

We adhere to the original settings specified in their uploaded codes, allowing for straightforward replication. Please refer to the detailed guidance provided for each type of watermark by accessing the following resources:
- KGW: [KGW](https://github.com/jwkirchenbauer/lm-watermarking)
- EXP: [EXP](https://github.com/jthickstun/watermark)
- SIR: [SIR](https://github.com/THU-BPM/Robust_Watermark)
- SynthID: [SynthID](https://github.com/google-deepmind/synthid-text)
- DTM: [DeepTextMark](https://github.com/tanvir097/DeepTextMark)
- TW: [TW](https://github.com/Kiode/Text_Watermark)
- LW: [LW](https://github.com/xlhex/NLG_api_watermark)
- PostMark: [PostMark](https://github.com/lilakk/PostMark)


## III. Other experiments - Watermark Removal Attacks
To compare our attack with others, we used the following settings:
- Dipper: [Dipper](https://github.com/martiansideofthemoon/ai-detection-paraphrases/tree/main) (Parameters: `lex = 60`, `order = 60`)
- Substitution Attack: [Substitution](https://github.com/THU-BPM/MarkLLM/blob/main/evaluation/tools/text_editor.py) (Parameter: `ratio = 0.7`).
- SIRA (self-information attack): [SIRA](https://github.com/Allencheng97/Self-information-Rewrite-Attack) (Parameter: `model = Meta-Llama-3-8B-Instruct`, `threshold = 30`)

## IV. Other experiments - Evaluation Metrics
To evaluate the performance of our watermarking method, we used the following metrics in folder `Evaluation_Metrics`:
- BERTScore: `BERTscore_Eval.py`
- Entity Similarity Score: `Entity_Similarity_Eval.py`


Enjoy the code!
