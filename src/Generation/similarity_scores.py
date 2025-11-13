import os
import torch
import numpy as np

# Handle potential import conflicts with sentence_transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: sentence_transformers import failed: {e}")
    print("Falling back to alternative similarity methods...")
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

from sklearn.metrics.pairwise import cosine_similarity

# Ensure the HF_HOME environment variable points to your desired cache location
os.environ["HF_TOKEN"] = "Your HF Token Here"
cache_dir = 'Your Cache Directory Here'

# Initialize fast sentence transformer for similarity (much faster than BLEURT)
if SENTENCE_TRANSFORMERS_AVAILABLE:
    try:
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    except Exception as e:
        print(f"Warning: Failed to initialize sentence transformer: {e}")
        sentence_model = None
        SENTENCE_TRANSFORMERS_AVAILABLE = False
else:
    sentence_model = None

# Cache for sentence embeddings to avoid recomputation
_embedding_cache = {}

# BERTScore model (lazy loading)
_bert_score_model = None

def get_sentence_embedding(sentence):
    """Get cached sentence embedding or compute and cache it."""
    if not SENTENCE_TRANSFORMERS_AVAILABLE or sentence_model is None:
        raise RuntimeError("Sentence transformers not available. Use BERTScore method instead.")
    
    if sentence in _embedding_cache:
        return _embedding_cache[sentence]
    
    embedding = sentence_model.encode([sentence])[0]
    _embedding_cache[sentence] = embedding
    return embedding

def calc_scores_bert(original_sentence, substitute_sentences):
    """
    BERTScore-based similarity calculation (faster than BLEURT, more accurate than sentence transformers).
    Returns F1 scores between 0 and 1.
    """
    try:
        if not substitute_sentences:
            return []
        
        from bert_score import score as bert_score
        
        # Compute BERTScore for each substitute sentence relative to the original
        references = [original_sentence] * len(substitute_sentences)
        P, R, F1 = bert_score(cands=substitute_sentences, refs=references, model_type="distilbert-base-uncased", verbose=False)
        return F1.tolist()  # Return F1 scores as they represent overall similarity
    except Exception as e:
        print("Error computing BERTScore:", e)
        return [0.5] * len(substitute_sentences)  # Return neutral scores on error

def calc_scores_fast(original_sentence, substitute_sentences):
    """
    Fast similarity calculation using sentence transformers instead of BLEURT.
    Returns similarity scores between 0 and 1.
    """
    try:
        if not substitute_sentences:
            return []
        
        # Get embeddings for all sentences
        original_embedding = get_sentence_embedding(original_sentence)
        substitute_embeddings = [get_sentence_embedding(sent) for sent in substitute_sentences]
        
        # Calculate cosine similarities
        similarities = cosine_similarity([original_embedding], substitute_embeddings)[0]
        
        # Normalize to [0, 1] range (cosine similarity is already in [-1, 1])
        normalized_scores = (similarities + 1) / 2
        
        return normalized_scores.tolist()
    except Exception as e:
        print("Error computing fast similarity scores:", e)
        return [0.5] * len(substitute_sentences)  # Return neutral scores on error

def calc_scores(original_sentence, substitute_sentences):
    """
    Original BLEURT-based scoring (kept for comparison/fallback).
    Use calc_scores_bert() or calc_scores_fast() for better performance.
    """
    try:
        from bleurt import score as bleurt_score
        # Initialize BLEURT scorer only when needed
        if not hasattr(calc_scores, 'bleurt_scorer'):
            calc_scores.bleurt_scorer = bleurt_score.BleurtScorer("Your BLEURT-20 Directory Here")
        
        # Compute BLEURT scores for each substitute sentence relative to the original
        references = [original_sentence] * len(substitute_sentences)
        bleurt_scores = calc_scores.bleurt_scorer.score(references=references, candidates=substitute_sentences)
        return bleurt_scores
    except Exception as e:
        print("Error computing BLEURT scores:", e)
        return []

def get_similarity_scores(original_sentence, substitute_sentences, method='bert'):
    """
    Unified interface for different similarity calculation methods.
    
    Args:
        original_sentence: The original sentence
        substitute_sentences: List of candidate sentences
        method: 'bert' (BERTScore), 'fast' (sentence transformers), or 'bleurt' (original)
    
    Returns:
        List of similarity scores
    """
    if method == 'bert':
        return calc_scores_bert(original_sentence, substitute_sentences)
    elif method == 'fast':
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            print("Warning: Sentence transformers not available, falling back to BERTScore")
            return calc_scores_bert(original_sentence, substitute_sentences)
        return calc_scores_fast(original_sentence, substitute_sentences)
    elif method == 'bleurt':
        return calc_scores(original_sentence, substitute_sentences)
    else:
        raise ValueError(f"Unknown method: {method}. Choose from 'bert', 'fast', or 'bleurt'")

