import os
# Ensure the HF_HOME environment variable points to your desired cache location
os.environ["HF_TOKEN"] = "Your HF Token Here"
cache_dir = 'Your Cache Directory Here'
import spacy
import json
from nltk.tokenize import word_tokenize
from transformers import RobertaTokenizer, RobertaForMaskedLM, AutoTokenizer, AutoModelForMaskedLM
import torch
import argparse
import time
import nltk
from utils_final import extract_entities_and_pos, preprocess_text, split_sentences, whole_context_process_sentence
from randomization import tournament_select_word
nlp = spacy.load("en_core_web_sm")

sampling_results = []

def apply_replacements(sentence, replacements):
    """
    Apply replacements to the sentence while preserving original formatting, spacing, and punctuation.
    """
    doc = nlp(sentence)  # Tokenize the sentence
    tokens = [token.text_with_ws for token in doc]  # Preserve original whitespace with tokens

    # Apply replacements based on token positions
    for position, target, replacement in replacements:
        if position < len(tokens) and tokens[position].strip() == target:
            tokens[position] = replacement + (" " if tokens[position].endswith(" ") else "")

    # Reassemble the sentence
    return "".join(tokens)

def process_text_with_whole_context(text, tokenizer, lm_model, Top_K, threshold, secret_key, m, c, h, alpha, output_name, batch_size=32, max_length=512, similarity_context_mode='whole'):
    """
    Enhanced text processing using sentence-prioritized context with full masked context for better candidate generation.
    """
    lines = text.splitlines(keepends=True)  # Retain original newline characters
    final_text = []
    total_randomized_words = 0
    total_words = len(word_tokenize(text))

    for line in lines:
        if line.strip():  # Process non-empty lines
            # Use sentence-prioritized context with full masked context for better candidate generation
            replacements, sampling_results_line = whole_context_process_sentence(
                text,  # Pass the full document context
                line.strip(), 
                tokenizer, lm_model, Top_K, threshold, 
                secret_key, m, c, h, alpha, output_name,
                batch_size=batch_size, max_length=max_length, similarity_context_mode=similarity_context_mode
            )
            
            # Add sampling results to the global list
            sampling_results.extend(sampling_results_line)

            # Apply replacements to the original line
            if replacements:
                randomized_line = apply_replacements(line, replacements)
                final_text.append(randomized_line)
                total_randomized_words += len(replacements)
            else:
                final_text.append(line)  # Keep the original line
        else:
            final_text.append(line)  # Preserve empty lines

    # Combine all lines while preserving formatting
    return "".join(final_text), total_randomized_words, total_words

def save_sampling_results(output_name):
    with open(f"{output_name}_Randomization.json", "w") as f:
        json.dump(sampling_results, f, indent=4)

def main(args):
    start_time_all = time.time()
    # Clear the cache
    torch.cuda.empty_cache()
    
    # Tokenizer and Model - Use specific classes for roberta-base, auto for others
    if args.model == 'roberta-base':
        tokenizer = RobertaTokenizer.from_pretrained(args.model)
        lm_model = RobertaForMaskedLM.from_pretrained(args.model, attn_implementation="eager")
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        lm_model = AutoModelForMaskedLM.from_pretrained(args.model, attn_implementation="eager")
    
    # Disable tokenizer length checking
    tokenizer.model_max_length = 512
    tokenizer.max_len = 512
    
    # Set model's max position embeddings to handle longer sequences
    if hasattr(lm_model.config, 'max_position_embeddings'):
        lm_model.config.max_position_embeddings = 512
    
    lm_model.eval()
    
    # Move model to GPU if available
    if torch.cuda.is_available():
        lm_model = lm_model.cuda()
        print(f"Model loaded on GPU: {torch.cuda.get_device_name()}")
    else:
        print("Model loaded on CPU")
    
    # Read json file
    N_start = 0
    N_end = 1000
    generated_data = []
    input_counter = 0
    saving_freq = 20
    Top_K = args.top_k
    threshold = args.threshold
    secret_key = args.secret_key
    m = args.m
    c = args.c
    h = args.h
    alpha = args.alpha
    data_model = args.data_model
    output_name = f"{args.split}_{data_model}_WHOLE_CONTEXT_BERTScore_threshold_{threshold}_KEY_{secret_key}_m{m}_c{c}_h{h}_alpha{alpha}_{N_start}_{N_end}"

    # Load data from the specified JSON file
    with open(args.data, 'r') as f:
        data = json.load(f)
        data = [{"Input": item["input"], "Original_output": item["output_only"]} for item in data[N_start:N_end]]

    print(f"Starting WHOLE CONTEXT processing with {len(data)} items")
    print(f"Full masked context: instruction + reference_context + masked_full_context")

    # Loop through the data
    for i, item in enumerate(data):
        start_time = time.time()
        print(f"Processing item {i+1} / {N_end - N_start}")
        text = item["Original_output"]
        query = item["Input"]
        final_text, total_randomized_words, total_words = process_text_with_whole_context(
            text, tokenizer, lm_model, Top_K, threshold, secret_key, m, c, h, alpha, output_name,
            batch_size=args.batch_size, max_length=args.max_length, similarity_context_mode=args.similarity_context
        )
        end_time = time.time()
        time_elapsed = end_time - start_time

        # Store the input and output in a dictionary
        data_dict = {
            "input": query,
            "Original_output": text,
            "Watermarked_output": final_text,
            "Total_randomized_words": total_randomized_words,
            "Total_words": total_words,
            "time": time_elapsed
        }
        save_sampling_results(output_name)
        # Append the dictionary to the list of generated data
        generated_data.append(data_dict)
        # Increment input counter
        input_counter += 1

        # Save the results frequently
        if input_counter % saving_freq == 0:
            # Check if the file exits
            if os.path.isfile(output_name + "_" + str(input_counter-saving_freq) + ".json"):
                os.remove(output_name + "_" + str(input_counter-saving_freq) + ".json")
            with open(output_name + "_" + str(input_counter) + ".json", "w") as json_file:
                json.dump(generated_data, json_file, indent=4)
    
    end_time_all = time.time()
    time_elapsed_all = end_time_all - start_time_all
    print(f"Total time elapsed: {time_elapsed_all} seconds")
    print(f"Total time per data: {time_elapsed_all / len(generated_data)} seconds")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Whole Context Watermark Generation')
    ### Data input
    parser.add_argument('--data', default='output_mistral_test_final.json', type=str, help='Output file name')
    parser.add_argument('--data_model', default='Mistral', type=str, choices=['Llama2', 'Misrtal', 'DeepSeek', 'Qwen',"Gemma"], help='Dataset model')
    parser.add_argument('--split', default='Test', type=str, choices=['Test', 'Train'], help='Dataset split (Test or Train)')
    ### Hyperparameters for candidate generation
    parser.add_argument('--model', default='roberta-base', type=str, help='Model for Masked LM to produce alternatives')
    parser.add_argument('--max_length', default=512, type=int, help='Maximum sequence length (default 512 to prevent indexing errors)')
    parser.add_argument('--batch_size', default=64, type=int, help='Batch size for MLM inference (optimized for A100)')
    parser.add_argument('--top_k', default=15, type=int, help='Top K alternatives to consider')
    parser.add_argument('--threshold', default=0.95, type=float, help='Threshold for BERTScore similarity')
    # Similarity scoring context mode
    parser.add_argument('--similarity_context', default='sentence', type=str, choices=['whole', 'sentence'], help='Use whole document context or only target sentence for BERTScore')
    ### Sampling
    parser.add_argument('--secret_key', default='Mistral_user_005', type=str, help='Secret key for randomization')
    parser.add_argument('--m', default=8, type=int, help='Number of tournament rounds')
    parser.add_argument('--c', default=3, type=int, help='Number of competitors per match')
    parser.add_argument('--h', default=4, type=int, help='Context size (number of left tokens to consider)')
    parser.add_argument('--alpha', default=1.2, type=float, help='Temperature scaling factor for softmax')


    main(parser.parse_args())
