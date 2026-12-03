import os
# Ensure the HF_HOME environment variable points to your desired cache location
os.environ["HF_TOKEN"] = "Your HF Token Here"
cache_dir = 'Your Cache Directory Here'

import re
import time
import math
import torch
import string
import spacy
import pandas as pd
import numpy as np
from nltk.tokenize import word_tokenize  # legacy tournament fallback / detector-compat only
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.corpus import wordnet as wn
import json
from filelock import FileLock
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from functools import lru_cache
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import multiprocessing as mp

# Persistent BERTScore model for watermark construction (bert-base-uncased).
# Avoids re-initializing BERT on every calc_scores_bert / context-group call.
_BERT_SCORE_MAX_CHARS = 2000  # Roughly 500 tokens
_BERT_SCORE_BATCH_SIZE = 64
_MLM_BATCH_SIZE_DEFAULT = 64
bert_scorer = None

# Optional runtime stats (used by benchmarking)
INFERENCE_STATS = {
    'mlm_forward_calls': 0,
    'mlm_sequences': 0,
    'bertscore_calls': 0,
    'bertscore_pairs': 0,
    'mlm_time_s': 0.0,
    'bertscore_time_s': 0.0,
    'nlp_preprocess_time_s': 0.0,
    'candidate_filter_time_s': 0.0,
    'spacy_full_calls': 0,
    'spacy_pos_pipe_calls': 0,
    'spacy_pos_sentences': 0,
    'candidates_lexical_in': 0,
    'candidates_after_lexical': 0,
    'candidates_after_pos': 0,
}


def reset_inference_stats():
    for k in INFERENCE_STATS:
        INFERENCE_STATS[k] = 0.0 if isinstance(INFERENCE_STATS[k], float) else 0


def set_similarity_batch_size(batch_size: int):
    """Update BERTScore mini-batch size for subsequent scoring calls."""
    global _BERT_SCORE_BATCH_SIZE
    _BERT_SCORE_BATCH_SIZE = int(batch_size)
    if bert_scorer is not None and hasattr(bert_scorer, 'batch_size'):
        bert_scorer.batch_size = _BERT_SCORE_BATCH_SIZE


try:
    from bert_score import BERTScorer
    from collections import defaultdict, OrderedDict

    _BERT_SCORE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    bert_scorer = BERTScorer(
        model_type="bert-base-uncased",
        device=_BERT_SCORE_DEVICE,
        batch_size=_BERT_SCORE_BATCH_SIZE,
    )
    SIMILARITY_AVAILABLE = True
    print(f"Persistent BERTScorer loaded on {_BERT_SCORE_DEVICE} (bert-base-uncased)")

    def _truncate_for_bertscore(text, max_chars=_BERT_SCORE_MAX_CHARS):
        return text[:max_chars] if len(text) > max_chars else text

    def _bertscore_encode_unique_once(cands, refs, batch_size):
        """
        Encode each unique reference (and unique candidate) once via bert_score
        embedding helpers, then compute pairwise F1 for the original pairs.
        Falls back to per-unique-ref score() grouping if helpers are unavailable.
        """
        try:
            from bert_score.utils import get_bert_embedding, bert_cos_score_idf
            from collections import defaultdict as _dd

            model = getattr(bert_scorer, '_model', None)
            tokenizer = getattr(bert_scorer, '_tokenizer', None)
            device = getattr(bert_scorer, 'device', _BERT_SCORE_DEVICE)
            idf_dict = getattr(bert_scorer, 'idf_dict', None)
            if model is None or tokenizer is None:
                raise RuntimeError('BERTScorer internals unavailable')
            if idf_dict is None:
                idf_dict = _dd(lambda: 1.0)

            unique_refs = list(dict.fromkeys(refs))
            unique_cands = list(dict.fromkeys(cands))

            ref_emb, ref_pad, ref_idf = get_bert_embedding(
                unique_refs, model, tokenizer, idf_dict,
                device=device, batch_size=batch_size,
            )
            cand_emb, cand_pad, cand_idf = get_bert_embedding(
                unique_cands, model, tokenizer, idf_dict,
                device=device, batch_size=batch_size,
            )

            ref_index = {r: i for i, r in enumerate(unique_refs)}
            cand_index = {c: i for i, c in enumerate(unique_cands)}

            # Rebuild pair-aligned tensors without re-encoding duplicates
            aligned_refs = torch.stack([ref_emb[ref_index[r]] for r in refs])
            aligned_cands = torch.stack([cand_emb[cand_index[c]] for c in cands])
            aligned_ref_pad = torch.stack([ref_pad[ref_index[r]] for r in refs])
            aligned_cand_pad = torch.stack([cand_pad[cand_index[c]] for c in cands])
            aligned_ref_idf = torch.stack([ref_idf[ref_index[r]] for r in refs])
            aligned_cand_idf = torch.stack([cand_idf[cand_index[c]] for c in cands])

            # Signature varies slightly across bert_score versions; try common forms.
            try:
                P, R, F1 = bert_cos_score_idf(
                    aligned_refs.unsqueeze(0),
                    aligned_cands.unsqueeze(0),
                    aligned_ref_idf.unsqueeze(0),
                    aligned_cand_idf.unsqueeze(0),
                    aligned_ref_pad.unsqueeze(0),
                    aligned_cand_pad.unsqueeze(0),
                )
            except TypeError:
                P, R, F1 = bert_cos_score_idf(
                    aligned_cands.unsqueeze(0),
                    aligned_refs.unsqueeze(0),
                    cand_idf=aligned_cand_idf.unsqueeze(0),
                    ref_idf=aligned_ref_idf.unsqueeze(0),
                    cand_masks=aligned_cand_pad.unsqueeze(0),
                    ref_masks=aligned_ref_pad.unsqueeze(0),
                )
            INFERENCE_STATS['bertscore_calls'] += 1
            f1 = F1.reshape(-1)
            return [float(x) for x in f1.detach().cpu().tolist()]
        except Exception:
            # Group by unique reference: one score() call per unique ref text
            groups = OrderedDict()
            for i, (cand, ref) in enumerate(zip(cands, refs)):
                groups.setdefault(ref, []).append((i, cand))

            scores = [0.0] * len(cands)
            for ref, items in groups.items():
                idxs = [i for i, _ in items]
                group_cands = [c for _, c in items]
                INFERENCE_STATS['bertscore_calls'] += 1
                _, _, F1 = bert_scorer.score(
                    group_cands, [ref] * len(group_cands), batch_size=batch_size
                )
                for i, s in zip(idxs, F1.tolist()):
                    scores[i] = s
            return scores

    def _bertscore_grouped_by_unique_ref(cands, refs, batch_size):
        """Score pairs with unique-reference encoding when supported."""
        return _bertscore_encode_unique_once(cands, refs, batch_size)

    def calc_scores_bert_batch(candidates, references, batch_size=None):
        """
        Score paired candidate/reference lists with the persistent BERTScorer.
        candidates[i] is scored against references[i].

        Groups by unique reference so identical sentence refs are scored together
        (one logical encode group per unique ref, with internal mini-batching).
        """
        if not candidates:
            return []
        if len(candidates) != len(references):
            raise ValueError(
                f"candidates ({len(candidates)}) and references ({len(references)}) "
                "must have the same length"
            )
        try:
            cands = [_truncate_for_bertscore(c) for c in candidates]
            refs = [_truncate_for_bertscore(r) for r in references]
            bs = _BERT_SCORE_BATCH_SIZE if batch_size is None else int(batch_size)
            INFERENCE_STATS['bertscore_pairs'] += len(cands)
            t0 = time.time()
            scores = _bertscore_grouped_by_unique_ref(cands, refs, bs)
            INFERENCE_STATS['bertscore_time_s'] += time.time() - t0
            return scores
        except Exception:
            return [0.5] * len(candidates)

    def calc_scores_bert(original_sentence, substitute_sentences):
        """BERTScore F1 for substitutes vs one shared reference (persistent scorer)."""
        if not substitute_sentences:
            return []
        references = [original_sentence] * len(substitute_sentences)
        return calc_scores_bert_batch(substitute_sentences, references)

    def get_similarity_scores(original_sentence, substitute_sentences, method='bert'):
        """Similarity function using the persistent BERTScorer."""
        if method == 'bert':
            return calc_scores_bert(original_sentence, substitute_sentences)
        return [0.5] * len(substitute_sentences)

except ImportError as e:
    print(f"Warning: bert_score import failed: {e}")
    print("Falling back to neutral similarity scores...")
    SIMILARITY_AVAILABLE = False
    from collections import defaultdict, OrderedDict

    def calc_scores_bert_batch(candidates, references, batch_size=None):
        """Fallback BERTScore batch function with neutral scores."""
        return [0.5] * len(candidates)

    def calc_scores_bert(original_sentence, substitute_sentences):
        """Fallback BERTScore function with neutral scores."""
        return [0.5] * len(substitute_sentences)

    def get_similarity_scores(original_sentence, substitute_sentences, method='bert'):
        """Fallback similarity function with neutral scores."""
        return [0.5] * len(substitute_sentences)

lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------------------------------
# Shared spaCy pipeline (loaded once; import `nlp` from this module elsewhere)
# Full pipeline used for document extraction (NER + parser + tagger + morph).
# Candidate POS tagging reuses the same model with NER/parser disabled via
# select_pipes — do not call spacy.load() again in Safeseal_gen_final.
# ---------------------------------------------------------------------------
nlp = spacy.load("en_core_web_sm")
_POS_PIPE_ENABLE = tuple(
    c for c in ("tok2vec", "tagger", "morphologizer", "attribute_ruler")
    if c in nlp.pipe_names
)


def _nlp_pos_pipe(sentences: List[str], batch_size: int = 64):
    """
    Batch POS/morph tagging for candidate sentences.
    Disables NER and dependency parsing; keeps tagger + morphologizer.
    """
    INFERENCE_STATS['spacy_pos_pipe_calls'] += 1
    INFERENCE_STATS['spacy_pos_sentences'] += len(sentences)
    disable = [p for p in nlp.pipe_names if p not in _POS_PIPE_ENABLE]
    with nlp.select_pipes(disable=disable):
        return list(nlp.pipe(sentences, batch_size=batch_size))

# Define the detailed whitelist of POS tags (excluding adverbs)
DETAILED_POS_WHITELIST = {
    'NN',  # Noun, singular or mass (e.g., dog, car)
    'NNS', # Noun, plural (e.g., dogs, cars)
    'VB',  # Verb, base form (e.g., run, eat)
    'VBD', # Verb, past tense (e.g., ran, ate)
    'VBG', # Verb, gerund or present participle (e.g., running, eating)
    'VBN', # Verb, past participle (e.g., run, eaten)
    'VBP', # Verb, non-3rd person singular present (e.g., run, eat)
    'VBZ', # Verb, 3rd person singular present (e.g., runs, eats)
    'JJ',  # Adjective (e.g., big, blue)
    'JJR', # Adjective, comparative (e.g., bigger, bluer)
    'JJS', # Adjective, superlative (e.g., biggest, bluest)
    'RB',  # Adverb (e.g., very, silently)
    'RBR', # Adverb, comparative (e.g., better)
    'RBS'  # Adverb, superlative (e.g., best)
}

# Coarse UPOS groups that are watermarkable
_COARSE_POS_OK = {"NOUN", "VERB", "ADJ", "ADV", "PROPN"}

# Morph features used for grammatical compatibility
_MORPH_KEYS_BY_POS = {
    "NOUN": ("Number",),
    "PROPN": ("Number",),
    "VERB": ("Tense", "VerbForm", "Number", "Person"),
    "ADJ": ("Degree", "Number"),
    "ADV": ("Degree",),
}

# Global caches for better performance
_pos_cache = {}
_antonym_cache = {}
_word_validity_cache = {}

# Module-level hardcoded antonyms (lowercase frozensets) — outside the hot filter loop
COMMON_ANTONYMS = {
    k: frozenset(v)
    for k, v in {
        'big': ['small', 'tiny', 'little'],
        'small': ['big', 'large', 'huge'],
        'large': ['small', 'tiny', 'little'],
        'good': ['bad', 'evil', 'wrong'],
        'bad': ['good', 'great', 'excellent'],
        'high': ['low'],
        'low': ['high'],
        'new': ['old'],
        'old': ['new'],
        'fast': ['slow'],
        'slow': ['fast'],
        'rich': ['poor'],
        'poor': ['rich'],
        'hot': ['cold'],
        'cold': ['hot'],
        'happy': ['sad', 'unhappy'],
        'sad': ['happy', 'joyful'],
        'true': ['false', 'untrue'],
        'false': ['true'],
        'real': ['fake', 'unreal'],
        'fake': ['real'],
        'up': ['down'],
        'down': ['up'],
        'yes': ['no'],
        'no': ['yes'],
        'alive': ['dead'],
        'dead': ['alive'],
        'safe': ['unsafe', 'dangerous'],
        'dangerous': ['safe'],
        'clean': ['dirty'],
        'dirty': ['clean'],
        'full': ['empty'],
        'empty': ['full'],
        'open': ['closed', 'shut'],
        'closed': ['open'],
        'begin': ['end', 'finish'],
        'end': ['begin', 'start'],
        'start': ['end', 'finish'],
        'finish': ['start', 'begin'],
        'first': ['last'],
        'last': ['first'],
    }.items()
}

MLM_INSTRUCTION = (
    "Given the full document context, replace the masked word with a word that fits "
    "grammatically, preserves the original meaning, and ensures natural flow in the document:"
)

@dataclass
class WatermarkTarget:
    """Metadata for one watermarkable position in a document."""
    sentence: str
    target: str
    token_index: int              # sentence-local spaCy token index
    doc_token_index: int          # document-level spaCy token index
    char_start: int               # absolute char start in document
    char_end: int                 # absolute char end in document
    sentence_char_start: int      # sentence span start in document
    sentence_char_end: int        # sentence span end in document
    spacy_pos: str = ""
    spacy_tag: str = ""
    morph: Dict[str, str] = field(default_factory=dict)
    sent_tokens: List[str] = field(default_factory=list)

    @property
    def key(self) -> Tuple[str, str, int, int]:
        """Unique key: sentence, target, local token index, char_start."""
        return (self.sentence, self.target, self.token_index, self.char_start)

    @property
    def rel_char_start(self) -> int:
        return self.char_start - self.sentence_char_start

    @property
    def rel_char_end(self) -> int:
        return self.char_end - self.sentence_char_start


@dataclass
class DocumentAnalysis:
    """Result of one full-document spaCy pass."""
    text: str
    doc: Any
    targets: List[WatermarkTarget]
    word_count: int


def _morph_dict(token) -> Dict[str, str]:
    """Extract morph features relevant to POS compatibility checks."""
    out = {}
    for key in ("Number", "Tense", "VerbForm", "Degree", "Person"):
        vals = token.morph.get(key)
        if vals:
            out[key] = vals[0] if isinstance(vals, (list, tuple)) else str(vals)
    return out


def analyze_document(text: str, doc=None) -> DocumentAnalysis:
    """
    Single full spaCy pass over the document: NER, POS, morph, deps, sents, offsets.
    Reuse the returned Doc throughout watermarking; do not call nlp(text) again.
    """
    t0 = time.time()
    if doc is None:
        doc = nlp(text)
        INFERENCE_STATS['spacy_full_calls'] += 1
    INFERENCE_STATS['nlp_preprocess_time_s'] += time.time() - t0

    targets: List[WatermarkTarget] = []
    for sent in doc.sents:
        sentence = text[sent.start_char:sent.end_char]
        sent_tokens = [t.text for t in sent]

        for token in sent:
            if token.ent_type_:
                continue
            if token.is_punct or token.is_space:
                continue
            if "-" in token.text or token.dep_ in {"compound", "amod"}:
                continue
            if token.pos_ == "VERB" and any(child.dep_ == "prt" for child in token.children):
                continue
            if token.tag_ not in DETAILED_POS_WHITELIST:
                continue

            local_idx = token.i - sent.start
            char_start = token.idx
            char_end = token.idx + len(token.text)
            if text[char_start:char_end] != token.text:
                continue

            targets.append(WatermarkTarget(
                sentence=sentence,
                target=token.text,
                token_index=local_idx,
                doc_token_index=token.i,
                char_start=char_start,
                char_end=char_end,
                sentence_char_start=sent.start_char,
                sentence_char_end=sent.end_char,
                spacy_pos=token.pos_,
                spacy_tag=token.tag_,
                morph=_morph_dict(token),
                sent_tokens=sent_tokens,
            ))

    word_count = sum(1 for t in doc if not t.is_space and not t.is_punct)
    return DocumentAnalysis(text=text, doc=doc, targets=targets, word_count=word_count)


def extract_document_targets(text: str, doc=None) -> List[WatermarkTarget]:
    """
    Extract all watermarkable positions across the entire document in one spaCy pass.
    Prefer analyze_document() when you also need the Doc / word count.
    """
    return analyze_document(text, doc=doc).targets


def extract_entities_and_pos(text):
    """
    Detect eligible tokens for replacement while skipping:
    - Named entities (e.g., names, locations, organizations).
    - Compound words (e.g., "Opteron-based").
    - Phrasal verbs (e.g., "make up", "focus on").
    - Punctuation and non-POS-whitelisted tokens.

    Returns legacy (sentence, target, sentence-local token index) triples.
    Prefer analyze_document() / extract_document_targets() for document-level batching.
    """
    return [
        (t.sentence, t.target, t.token_index)
        for t in extract_document_targets(text)
    ]

def preprocess_text(text):
    """
    Preprocesses the text to handle abbreviations, titles, and edge cases
    where a period or other punctuation does not signify a sentence end.
    Ensures figures, acronyms, and short names are left untouched.
    """
    # Protect common abbreviations like "U.S." and "Corp."
    text = re.sub(r'\b(U\.S|U\.K|Corp|Inc|Ltd)\.', r'\1<PERIOD>', text)
    
    # Protect floating-point numbers or ranges like "3.57" or "1.48–2.10"
    text = re.sub(r'(\b\d+)\.(\d+)', r'\1<PERIOD>\2', text)
    
    # Avoid modifying standalone single-letter initials in names (e.g., "J. Smith")
    text = re.sub(r'\b([A-Z])\.(?=\s[A-Z])', r'\1<PERIOD>', text)

    # Protect acronym-like patterns with dots, such as "F.B.I."
    text = re.sub(r'\b([A-Z]\.){2,}[A-Z]\.', lambda m: m.group(0).replace('.', '<PERIOD>'), text)

    return text

def split_sentences(text):
    """
    Splits text into sentences while preserving original newlines exactly.
    - Protects abbreviations, acronyms, and floating-point numbers.
    - Only adds newlines where necessary without duplicating them.
    """
    # Step 1: Protect abbreviations, floating numbers, acronyms
    text = re.sub(r'\b(U\.S\.|U\.K\.|Inc\.|Ltd\.|Corp\.|e\.g\.|i\.e\.|etc\.)\b', r'\1<ABBR>', text)
    text = re.sub(r'(\b\d+)\.(\d+)', r'\1<FLOAT>\2', text)
    text = re.sub(r'\b([A-Z]\.){2,}[A-Z]\.', lambda m: m.group(0).replace('.', '<ABBR>'), text)

    # Step 2: Identify sentence boundaries without duplicating newlines
    sentences = []
    for line in text.splitlines(keepends=True):  # Retain original newlines
        # Split only if punctuation marks end a sentence
        split_line = re.split(r'(?<=[.!?])\s+', line.strip())
        sentences.extend([segment + "\n" if line.endswith("\n") else segment for segment in split_line])

    # Step 3: Restore protected patterns
    return [sent.replace('<ABBR>', '.').replace('<FLOAT>', '.') for sent in sentences]

AGRICULTURAL_TERMS = frozenset({
    'soybean', 'corn', 'maize', 'wheat', 'rice', 'barley', 'oats', 'sorghum',
    'millet', 'grain', 'cereal', 'pulse', 'bean', 'legume',
})
_CATEGORY_HYPERNYM_KEYWORDS = (
    'crop', 'grain', 'fruit', 'animal', 'bird', 'fish', 'company',
    'country', 'city', 'brand', 'product', 'food', 'vehicle',
)


@lru_cache(maxsize=20000)
def _cached_synsets(word: str):
    """Bounded WordNet synset cache (lowercase keys)."""
    return wn.synsets(word)


@lru_cache(maxsize=10000)
def is_valid_word(word):
    """Check if a word is valid using WordNet (cached)."""
    return bool(_cached_synsets(word.lower()))


@lru_cache(maxsize=5000)
def get_word_pos_tags(word):
    """
    Legacy isolated-word POS (deprecated). Prefer contextual tags from the
    document Doc / _nlp_pos_pipe on substituted sentences.
    Returns (penn_tag, upos) using spaCy only — NLTK pos_tag removed.
    """
    docs = _nlp_pos_pipe([word], batch_size=1)
    if not docs or len(docs[0]) == 0:
        return "", ""
    tok = docs[0][0]
    return tok.tag_, tok.pos_


@lru_cache(maxsize=5000)
def get_word_lemma(word):
    """Get lemmatized form of a word via WordNet (cached)."""
    return lemmatizer.lemmatize(word)


@lru_cache(maxsize=5000)
def get_word_antonyms(word):
    """
    Antonyms for a word (cached). Returns a frozenset of lowercase surface forms.
    """
    antonyms = set()
    for syn in _cached_synsets(word.lower()):
        for lem in syn.lemmas():
            for ant in lem.antonyms():
                ant_name = ant.name().split('.')[0].lower()
                antonyms.add(ant_name)
                for alt_syn in _cached_synsets(ant_name):
                    for alt_lem in alt_syn.lemmas():
                        antonyms.add(alt_lem.name().split('.')[0].lower())
    return frozenset(antonyms)


@lru_cache(maxsize=50000)
def _are_semantically_compatible(target: str, candidate: str) -> bool:
    """
    Check if target and candidate are semantically compatible for replacement.
    Returns False if they are specific nouns in the same category (e.g., different crops).
    Cached with bounded LRU — keys are lowercased.
    """
    target = target.lower()
    candidate = candidate.lower()
    try:
        if target in AGRICULTURAL_TERMS and candidate in AGRICULTURAL_TERMS and target != candidate:
            return False

        target_synsets = _cached_synsets(target)
        cand_synsets = _cached_synsets(candidate)
        if not target_synsets or not cand_synsets:
            return True

        max_similarity = 0.0
        for t_syn in target_synsets:
            for c_syn in cand_synsets:
                try:
                    similarity = t_syn.path_similarity(c_syn) or 0.0
                    if similarity > max_similarity:
                        max_similarity = similarity
                except Exception:
                    pass

        if max_similarity > 0.5:
            return True

        target_hypernyms = set()
        for syn in target_synsets:
            for hypernym in syn.hypernyms():
                target_hypernyms.add(hypernym)

        cand_hypernyms = set()
        for syn in cand_synsets:
            for hypernym in syn.hypernyms():
                cand_hypernyms.add(hypernym)

        common_hypernyms = target_hypernyms & cand_hypernyms
        for hypernym in common_hypernyms:
            siblings = hypernym.hyponyms()
            if len(siblings) > 3:
                hypernym_name = hypernym.name().split('.')[0]
                if any(keyword in hypernym_name for keyword in _CATEGORY_HYPERNYM_KEYWORDS):
                    return False

        return True
    except Exception:
        return True


@dataclass
class DocumentContextIndex:
    """
    Precomputed sentence split + per-sentence token lengths for whole-context MLM.
    Avoids re-splitting / re-encoding the document for every watermarkable word.
    """
    sentences: List[str]
    sent_token_lens: List[int]
    _lookup: Dict[str, int] = field(default_factory=dict)
    _window_cache: Dict[Tuple[int, int], str] = field(default_factory=dict)

    def find_sentence_index(self, target_sentence: str) -> Optional[int]:
        key = target_sentence.strip()
        if key in self._lookup:
            return self._lookup[key]
        for i, sent in enumerate(self.sentences):
            if key in sent.strip() or key == sent.strip():
                self._lookup[key] = i
                return i
        return None

    def context_for_sentence(self, sent_idx: int, max_tokens: int) -> str:
        """
        Expand around sent_idx using precomputed sentence token lengths
        (no repeated tokenizer.encode of growing windows).
        """
        cache_key = (sent_idx, max_tokens)
        if cache_key in self._window_cache:
            return self._window_cache[cache_key]

        n = len(self.sentences)
        total = self.sent_token_lens[sent_idx]
        start = end = sent_idx
        if total > max_tokens:
            ctx = self.sentences[sent_idx]
            self._window_cache[cache_key] = ctx
            return ctx

        # Grow symmetrically using additive lengths (+1 approx for join space)
        while True:
            expanded = False
            if start > 0:
                add = self.sent_token_lens[start - 1] + 1
                if total + add <= max_tokens:
                    start -= 1
                    total += add
                    expanded = True
            if end + 1 < n:
                add = self.sent_token_lens[end + 1] + 1
                if total + add <= max_tokens:
                    end += 1
                    total += add
                    expanded = True
            if not expanded:
                break

        ctx = " ".join(self.sentences[start:end + 1])
        self._window_cache[cache_key] = ctx
        return ctx


def build_document_context_index(full_text: str, tokenizer) -> DocumentContextIndex:
    """Split document once and precompute per-sentence token lengths."""
    sentences = split_sentences(full_text)
    if not sentences:
        sentences = [full_text]
    sent_token_lens = []
    for sent in sentences:
        try:
            sent_token_lens.append(len(tokenizer.encode(sent, add_special_tokens=False)))
        except Exception:
            sent_token_lens.append(max(1, len(sent.split())))
    lookup = {s.strip(): i for i, s in enumerate(sentences)}
    return DocumentContextIndex(
        sentences=sentences,
        sent_token_lens=sent_token_lens,
        _lookup=lookup,
    )


def create_context_windows(
    full_text,
    target_sentence,
    target_word,
    tokenizer,
    max_tokens=400,
    context_index: Optional[DocumentContextIndex] = None,
):
    """
    Create context windows around the target sentence for whole-context MLM.
    Prefer passing a precomputed DocumentContextIndex to avoid repeated splits/encodes.
    Returns a list whose last element is the widest fitting window (API compat).
    """
    index = context_index or build_document_context_index(full_text, tokenizer)
    sent_idx = index.find_sentence_index(target_sentence)
    if sent_idx is None:
        return [target_sentence]

    # Always include sentence-only, then the max-fitting expanded window
    best = index.context_for_sentence(sent_idx, max_tokens)
    if best == target_sentence:
        return [target_sentence]
    return [target_sentence, best]

def _create_intelligent_context(full_text, target_word, target_sentence_idx, tokenizer, max_tokens):
    """
    Create intelligent context that prioritizes sentence boundaries while respecting token limits.
    Strategy: Target sentence → Nearby sentences → Word-level expansion
    """
    sentences = split_sentences(full_text)
    
    # Strategy 1: Always start with the target sentence
    target_sentence = sentences[target_sentence_idx]
    try:
        target_sentence_tokens = len(tokenizer.encode(target_sentence))
    except Exception as e:
        target_sentence_tokens = 1000  # Fallback to assume it's too long
    
    if target_sentence_tokens > max_tokens:
        # If even target sentence is too long, truncate intelligently
        return _truncate_sentence_intelligently(target_sentence, target_word, tokenizer, max_tokens)
    
    # Strategy 2: Expand sentence-by-sentence around target sentence
    best_context = target_sentence
    best_token_count = target_sentence_tokens
    
    # Try adding sentences before and after the target sentence
    for sentence_radius in range(1, min(len(sentences), 20)):  # Max 20 sentences radius
        start_idx = max(0, target_sentence_idx - sentence_radius)
        end_idx = min(len(sentences), target_sentence_idx + sentence_radius + 1)
        
        # Create context with complete sentences
        context_sentences = sentences[start_idx:end_idx]
        context_window = " ".join(context_sentences)
        try:
            token_count = len(tokenizer.encode(context_window))
        except Exception as e:
            token_count = 1000  # Fallback to assume it's too long
        
        if token_count <= max_tokens:
            # This sentence expansion fits, keep it as our best option
            best_context = context_window
            best_token_count = token_count
        else:
            # This expansion is too big, stop here
            break
    
    # Strategy 3: If we have room left, try word-level expansion within the best sentence context
    remaining_tokens = max_tokens - best_token_count
    if remaining_tokens > 50:  # If we have significant room left
        enhanced_context = _enhance_with_word_expansion(
            full_text, target_word, best_context, tokenizer, remaining_tokens
        )
        if enhanced_context:
            return enhanced_context
    
    return best_context

def _enhance_with_word_expansion(full_text, target_word, current_context, tokenizer, remaining_tokens):
    """
    Enhance the current sentence-based context with word-level expansion if there's room.
    """
    words = full_text.split()
    target_word_idx = None
    
    # Find target word position in full text
    for i, word in enumerate(words):
        if word.lower() == target_word.lower():
            target_word_idx = i
            break
    
    if target_word_idx is None:
        return current_context
    
    # Try to expand word-by-word around the target word
    try:
        current_tokens = len(tokenizer.encode(current_context))
    except Exception as e:
        print(f"WARNING: Error encoding current context: {e}")
        current_tokens = 1000  # Fallback to assume it's too long
    
    for expansion_size in range(1, min(len(words), 100)):  # Max 100 words expansion
        start_word = max(0, target_word_idx - expansion_size)
        end_word = min(len(words), target_word_idx + expansion_size + 1)
        
        expanded_context = " ".join(words[start_word:end_word])
        try:
            expanded_tokens = len(tokenizer.encode(expanded_context))
        except Exception as e:
            expanded_tokens = 1000  # Fallback to assume it's too long
        
        if expanded_tokens <= current_tokens + remaining_tokens:
            # This expansion fits within our remaining token budget
            return expanded_context
        else:
            # This expansion is too big, stop here
            break
    
    return current_context

def _truncate_sentence_intelligently(sentence, target_word, tokenizer, max_tokens):
    """
    Intelligently truncate a sentence while preserving context around the target word.
    """
    words = sentence.split()
    target_word_idx = None
    
    # Find target word position
    for i, word in enumerate(words):
        if word.lower() == target_word.lower():
            target_word_idx = i
            break
    
    if target_word_idx is None:
        # If target word not found, truncate from the end
        truncated = " ".join(words)
        try:
            while len(tokenizer.encode(truncated)) > max_tokens and len(words) > 1:
                words = words[:-1]
                truncated = " ".join(words)
        except Exception as e:
            # Fallback: return first few words
            truncated = " ".join(words[:10]) if len(words) >= 10 else " ".join(words)
        return truncated
    
    # Truncate symmetrically around target word
    context_words = 10  # Start with 10 words before/after
    while context_words > 0:
        start_word = max(0, target_word_idx - context_words)
        end_word = min(len(words), target_word_idx + context_words + 1)
        truncated_sentence = " ".join(words[start_word:end_word])
        
        try:
            if len(tokenizer.encode(truncated_sentence)) <= max_tokens:
                return truncated_sentence
        except Exception as e:
            # Continue to next iteration
            pass
        
        context_words -= 1
    
    # Fallback: just the target word with minimal context
    return f"... {target_word} ..."

def _intelligent_token_slicing(input_text, tokenizer, max_length=512, mask_token_id=None):
    """
    Intelligently slice input text to fit within max_length tokens while preserving the mask token.
    Strategy: Preserve mask token and surrounding context, remove excess tokens from less important areas.
    
    Args:
        input_text: The full input text to be tokenized
        tokenizer: The tokenizer to use
        max_length: Maximum allowed sequence length (default 512)
        mask_token_id: The mask token ID to preserve
    
    Returns:
        Tuple of (sliced_input_ids, mask_position_in_sliced)
    """
    # First, tokenize the full input
    input_ids = tokenizer.encode(input_text, add_special_tokens=True)
    
    # If already within limits, return as is
    if len(input_ids) <= max_length:
        mask_pos = input_ids.index(mask_token_id) if mask_token_id in input_ids else None
        return input_ids, mask_pos
    
    # Find mask token position
    mask_positions = [i for i, token_id in enumerate(input_ids) if token_id == mask_token_id]
    
    if not mask_positions:
        # No mask token found, truncate from the end
        return input_ids[:max_length], None
    
    mask_pos = mask_positions[0]  # Use first mask token
    
    # Calculate how many tokens we need to remove
    excess_tokens = len(input_ids) - max_length
    
    # Strategy: Remove tokens from both ends while preserving mask context
    # Reserve some context around the mask token
    mask_context_size = min(50, max_length // 4)  # Reserve 25% of max_length or 50 tokens, whichever is smaller
    
    # Calculate available space for context around mask
    available_before = min(mask_pos, mask_context_size)
    available_after = min(len(input_ids) - mask_pos - 1, mask_context_size)
    
    # Calculate how much to remove from each end
    tokens_to_remove_before = max(0, mask_pos - available_before)
    tokens_to_remove_after = max(0, (len(input_ids) - mask_pos - 1) - available_after)
    
    # Initialize removal variables
    remove_before = 0
    remove_after = 0
    
    # Distribute excess tokens proportionally
    if excess_tokens > 0:
        if tokens_to_remove_before + tokens_to_remove_after >= excess_tokens:
            # We can remove enough from the ends
            if tokens_to_remove_before >= excess_tokens // 2:
                remove_before = excess_tokens // 2
                remove_after = excess_tokens - remove_before
            else:
                remove_before = tokens_to_remove_before
                remove_after = min(tokens_to_remove_after, excess_tokens - remove_before)
        else:
            # Need to remove more aggressively
            remove_before = tokens_to_remove_before
            remove_after = tokens_to_remove_after
            remaining_excess = excess_tokens - remove_before - remove_after
            
            # Remove remaining excess from the end
            if remaining_excess > 0:
                remove_after += remaining_excess
    
    # Calculate final indices
    start_idx = remove_before
    end_idx = len(input_ids) - remove_after
    
    # Ensure we don't exceed max_length
    if end_idx - start_idx > max_length:
        # Center around mask token
        half_length = max_length // 2
        start_idx = max(0, mask_pos - half_length)
        end_idx = min(len(input_ids), start_idx + max_length)
    
    # Slice the input_ids
    sliced_input_ids = input_ids[start_idx:end_idx]
    
    # Debug information
    if len(sliced_input_ids) > max_length:
        # Force truncation as final fallback
        sliced_input_ids = sliced_input_ids[:max_length]
    
    # Adjust mask position for the sliced sequence
    adjusted_mask_pos = mask_pos - start_idx
    
    return sliced_input_ids, adjusted_mask_pos

def _create_word_level_context(full_text, target_word, tokenizer, max_tokens):
    """
    Create context by expanding word-by-word around the target word until reaching token limit.
    This maximizes context while respecting tokenizer limits.
    """
    words = full_text.split()
    target_word_idx = None
    
    # Find target word position in full text
    for i, word in enumerate(words):
        if word.lower() == target_word.lower():
            target_word_idx = i
            break
    
    if target_word_idx is None:
        # Fallback: expand from beginning until token limit
        return _expand_from_start(words, tokenizer, max_tokens)
    
    # Word-by-word expansion around target word
    return _expand_around_target(words, target_word_idx, tokenizer, max_tokens)

def _expand_around_target(words, target_idx, tokenizer, max_tokens):
    """
    Expand word-by-word around target word until reaching token limit.
    """
    best_context = ""
    best_token_count = 0
    
    # Try different expansion sizes
    for expansion_size in range(1, min(len(words), 200)):  # Max 200 words expansion
        start_word = max(0, target_idx - expansion_size)
        end_word = min(len(words), target_idx + expansion_size + 1)
        
        context_window = " ".join(words[start_word:end_word])
        try:
            token_count = len(tokenizer.encode(context_window))
        except Exception as e:
            token_count = 1000  # Fallback to assume it's too long
        
        if token_count <= max_tokens:
            # This expansion fits, keep it as our best option
            best_context = context_window
            best_token_count = token_count
        else:
            # This expansion is too big, stop here
            break
    
    # If we found a good context, return it
    if best_context:
        return best_context
    
    # Fallback: minimal context around target word
    start_word = max(0, target_idx - 5)
    end_word = min(len(words), target_idx + 6)
    return " ".join(words[start_word:end_word])

def _expand_from_start(words, tokenizer, max_tokens):
    """
    Expand from the start of the text until reaching token limit.
    """
    for end_idx in range(len(words), 0, -1):
        context_window = " ".join(words[:end_idx])
        try:
            if len(tokenizer.encode(context_window)) <= max_tokens:
                return context_window
        except Exception as e:
            # Continue to next iteration
            pass
    
    # Fallback: first few words
    return " ".join(words[:10]) if len(words) >= 10 else " ".join(words)

def _mask_at_char_span(text: str, rel_start: int, rel_end: int, mask_token: str) -> str:
    """Replace exactly one span in text with the mask token (position-safe)."""
    return text[:rel_start] + mask_token + text[rel_end:]


def _build_mlm_input_text(
    target: WatermarkTarget,
    tokenizer,
    full_text: str,
    max_context_tokens: int,
    similarity_context_mode: str,
    context_index: Optional[DocumentContextIndex] = None,
) -> Tuple[str, str]:
    """
    Build one independently masked MLM sequence for a target.
    Returns (input_text, context_used_for_similarity).

    Sentence mode: sentence-only context; skips whole-document window construction.
    Whole mode: uses cached DocumentContextIndex (split/tokenize once per document).
    Never concatenates multiple sentences into one masked multi-target sequence.
    """
    sentence = target.sentence
    rel_start, rel_end = target.rel_char_start, target.rel_char_end

    if similarity_context_mode == 'sentence':
        context = sentence
        masked_context = _mask_at_char_span(sentence, rel_start, rel_end, tokenizer.mask_token)
    else:
        context_windows = create_context_windows(
            full_text, sentence, target.target, tokenizer,
            max_tokens=max_context_tokens, context_index=context_index,
        )
        context = context_windows[-1]
        masked_sentence = _mask_at_char_span(sentence, rel_start, rel_end, tokenizer.mask_token)
        if sentence in context:
            masked_context = context.replace(sentence, masked_sentence, 1)
        else:
            masked_context = context.replace(target.target, tokenizer.mask_token, 1)

    input_text = f"{MLM_INSTRUCTION} {context} {tokenizer.sep_token} {masked_context}"
    return input_text, context


def _encode_mlm_sequence(input_text: str, tokenizer, max_length: int = 512):
    """
    Tokenize an MLM input and truncate to max_length while preserving the mask token.
    Returns (input_ids, mask_position) or (None, None) if the mask cannot be kept.
    """
    try:
        input_ids, mask_pos = _intelligent_token_slicing(
            input_text, tokenizer, max_length=max_length, mask_token_id=tokenizer.mask_token_id
        )
        if mask_pos is None or mask_pos >= len(input_ids):
            return None, None
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            if tokenizer.mask_token_id not in input_ids:
                return None, None
            mask_pos = input_ids.index(tokenizer.mask_token_id)
        return input_ids, mask_pos
    except Exception:
        try:
            input_ids = tokenizer.encode(input_text, add_special_tokens=True)
            if tokenizer.mask_token_id not in input_ids:
                return None, None
            mask_pos = input_ids.index(tokenizer.mask_token_id)
            if len(input_ids) > max_length:
                # Center truncate around mask
                half = max_length // 2
                start = max(0, mask_pos - half)
                end = start + max_length
                if end > len(input_ids):
                    end = len(input_ids)
                    start = max(0, end - max_length)
                input_ids = input_ids[start:end]
                if tokenizer.mask_token_id not in input_ids:
                    return None, None
                mask_pos = input_ids.index(tokenizer.mask_token_id)
            return input_ids, mask_pos
        except Exception:
            return None, None


def _bucket_by_length(encoded_items: List[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, Any]]]:
    """
    Sort by sequence length and pack into batches of up to batch_size.
    Length-similar items share a batch so dynamic padding wastes less memory.
    """
    if not encoded_items:
        return []
    sorted_items = sorted(encoded_items, key=lambda x: len(x['input_ids']))
    return [sorted_items[i:i + batch_size] for i in range(0, len(sorted_items), batch_size)]


def _pad_batch(batch_items: List[Dict[str, Any]], tokenizer, max_length: int = 512):
    """Dynamically pad a length-bucketed batch to the max length in that batch (capped)."""
    max_len = min(max(len(item['input_ids']) for item in batch_items), max_length)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    padded_inputs = []
    attention_masks = []
    mask_positions = []
    metas = []

    for item in batch_items:
        ids = item['input_ids'][:max_len]
        mask_pos = item['mask_pos']
        if mask_pos >= len(ids):
            continue
        attn = [1] * len(ids) + [0] * (max_len - len(ids))
        padded = ids + [pad_id] * (max_len - len(ids))
        padded_inputs.append(padded)
        attention_masks.append(attn)
        mask_positions.append(mask_pos)
        metas.append(item)

    return padded_inputs, attention_masks, mask_positions, metas


def _get_mlm_encoder_and_head(lm_model):
    """
    Resolve encoder + MLM head for mask-position-only projection.
    Supports RoBERTa / BERT-style HuggingFace MaskedLM wrappers.
    """
    if hasattr(lm_model, 'roberta') and hasattr(lm_model, 'lm_head'):
        return lm_model.roberta, lm_model.lm_head, 'lm_head'
    if hasattr(lm_model, 'bert') and hasattr(lm_model, 'cls'):
        return lm_model.bert, lm_model.cls, 'cls'
    if hasattr(lm_model, 'bert') and hasattr(lm_model, 'lm_head'):
        return lm_model.bert, lm_model.lm_head, 'lm_head'
    if hasattr(lm_model, 'distilbert') and hasattr(lm_model, 'vocab_transform'):
        return lm_model.distilbert, lm_model, 'distilbert_mlm'
    base = getattr(lm_model, 'base_model', None)
    if base is None and hasattr(lm_model, 'get_base_model'):
        base = lm_model.get_base_model()
    head = getattr(lm_model, 'lm_head', None) or getattr(lm_model, 'cls', None)
    if base is not None and head is not None:
        return base, head, 'lm_head'
    return None, None, None


def _run_mlm_forward_full(lm_model, padded_inputs, attention_masks):
    """Baseline full MLM forward: logits shape [batch, seq_len, vocab]."""
    with torch.inference_mode():
        device = next(lm_model.parameters()).device
        input_tensor = torch.tensor(padded_inputs, dtype=torch.long, device=device)
        attention_tensor = torch.tensor(attention_masks, dtype=torch.long, device=device)

        if device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                outputs = lm_model(input_tensor, attention_mask=attention_tensor)
        else:
            outputs = lm_model(input_tensor, attention_mask=attention_tensor)
        return outputs.logits


def _run_mlm_forward_mask_only(lm_model, padded_inputs, attention_masks, mask_positions):
    """
    Encoder forward + lm_head only at masked positions.

    Returns logits of shape [batch_size, vocab_size] (not [B, L, V]).
    Falls back to full forward + gather if encoder/head cannot be resolved.
    """
    encoder, head, head_kind = _get_mlm_encoder_and_head(lm_model)

    with torch.inference_mode():
        device = next(lm_model.parameters()).device
        input_tensor = torch.tensor(padded_inputs, dtype=torch.long, device=device)
        attention_tensor = torch.tensor(attention_masks, dtype=torch.long, device=device)
        mask_idx = torch.tensor(mask_positions, dtype=torch.long, device=device)

        if encoder is None or head is None:
            full_logits = _run_mlm_forward_full(lm_model, padded_inputs, attention_masks)
            return full_logits[torch.arange(full_logits.size(0), device=device), mask_idx]

        def _forward():
            enc_out = encoder(input_tensor, attention_mask=attention_tensor)
            hidden = enc_out.last_hidden_state if hasattr(enc_out, 'last_hidden_state') else enc_out[0]
            # Gather masked-position hidden states: [B, H]
            b_idx = torch.arange(hidden.size(0), device=device)
            mask_hidden = hidden[b_idx, mask_idx]
            if head_kind == 'distilbert_mlm':
                # DistilBertForMaskedLM applies transform + projector manually
                prediction_logits = lm_model.vocab_transform(mask_hidden)
                prediction_logits = torch.nn.functional.gelu(prediction_logits)
                prediction_logits = lm_model.vocab_layer_norm(prediction_logits)
                return lm_model.vocab_projector(prediction_logits)
            return head(mask_hidden)

        if device.type == 'cuda':
            with torch.amp.autocast('cuda'):
                return _forward()
        return _forward()


def _run_mlm_forward(lm_model, padded_inputs, attention_masks, mask_positions=None):
    """
    Batched MLM forward. When mask_positions is provided, uses mask-only projection.
    """
    if mask_positions is not None:
        return _run_mlm_forward_mask_only(
            lm_model, padded_inputs, attention_masks, mask_positions
        )
    return _run_mlm_forward_full(lm_model, padded_inputs, attention_masks)


def document_mlm_inference(
    full_text: str,
    targets: List[WatermarkTarget],
    tokenizer,
    lm_model,
    Top_K: int = 20,
    batch_size: int = 32,
    max_context_tokens: int = 400,
    max_length: int = 512,
    similarity_context_mode: str = 'sentence',
    similarity_batch_size: Optional[int] = None,
    use_mask_only_lm_head: bool = True,
):
    """
    Document-level MLM candidate generation.

    - One independently masked sequence per target (sentence context by default).
    - Sequences from different sentences share MLM batches (length-bucketed).
    - Mask-position-only lm_head projection (optional, default on).
    - Filtering runs after each batch; BERTScore is deferred to a single doc-level pass.
    """
    if not targets:
        return {}

    # Whole-context mode: split + per-sentence token lengths once for the document
    context_index = None
    if similarity_context_mode != 'sentence':
        context_index = build_document_context_index(full_text, tokenizer)

    # 1) Build & encode one masked sequence per target
    encoded_items: List[Dict[str, Any]] = []
    for target in targets:
        input_text, context = _build_mlm_input_text(
            target, tokenizer, full_text, max_context_tokens, similarity_context_mode,
            context_index=context_index,
        )
        input_ids, mask_pos = _encode_mlm_sequence(input_text, tokenizer, max_length=max_length)
        if input_ids is None or mask_pos is None:
            continue
        encoded_items.append({
            'input_ids': input_ids,
            'mask_pos': mask_pos,
            'target': target,
            'context': context,
        })

    if not encoded_items:
        return {}

    # 2) Length-bucket + batched MLM forwards across the whole document
    filtered_results: Dict[Tuple, Dict[str, Any]] = {}
    mlm_t0 = time.time()
    for batch_items in _bucket_by_length(encoded_items, batch_size):
        padded_inputs, attention_masks, mask_positions, metas = _pad_batch(
            batch_items, tokenizer, max_length=max_length
        )
        if not padded_inputs:
            continue

        INFERENCE_STATS['mlm_forward_calls'] += 1
        INFERENCE_STATS['mlm_sequences'] += len(metas)

        if use_mask_only_lm_head:
            # [B, V] — lm_head only at masked positions
            mask_logits = _run_mlm_forward_mask_only(
                lm_model, padded_inputs, attention_masks, mask_positions
            )
        else:
            full_logits = _run_mlm_forward_full(lm_model, padded_inputs, attention_masks)
            device = full_logits.device
            b_idx = torch.arange(full_logits.size(0), device=device)
            mask_idx = torch.tensor(mask_positions, dtype=torch.long, device=device)
            mask_logits = full_logits[b_idx, mask_idx]

        # Vectorized Top-K; one CPU sync; convert_ids_to_tokens (no softmax, no per-id decode)
        topk_ids = torch.topk(mask_logits, k=min(Top_K, mask_logits.size(-1)), dim=-1).indices
        topk_ids_cpu = topk_ids.detach().to('cpu')
        flat_ids = topk_ids_cpu.reshape(-1).tolist()
        raw_tokens = tokenizer.convert_ids_to_tokens(flat_ids)
        # Strip BPE markers (RoBERTa Ġ, SentencePiece ▁, WordPiece ##)
        decoded_flat = [
            (t or "").lstrip('Ġ▁').replace('##', '').strip()
            for t in raw_tokens
        ]
        k = topk_ids_cpu.size(1)
        decoded_batch = [
            [decoded_flat[i * k + j] for j in range(k)]
            for i in range(topk_ids_cpu.size(0))
        ]

        for i, meta in enumerate(metas):
            target: WatermarkTarget = meta['target']
            words = decoded_batch[i]
            # Cheap lexical filters only; contextual POS is deferred to one doc-level pass
            lexical_ok = _lexical_filter_candidates(target, words)
            if lexical_ok:
                filtered_results[target.key] = {
                    'filtered_words': lexical_ok,
                    'context': meta['context'],
                    'target_meta': target,
                }

    INFERENCE_STATS['mlm_time_s'] += time.time() - mlm_t0

    # 3) Document-level contextual POS via nlp_pos.pipe, then BERTScore
    if not filtered_results:
        return {}

    filter_t0 = time.time()
    filtered_results = _apply_contextual_pos_filter(filtered_results)
    INFERENCE_STATS['candidate_filter_time_s'] += time.time() - filter_t0

    if not filtered_results:
        return {}
    return _batch_similarity_scoring(
        filtered_results, tokenizer, similarity_batch_size=similarity_batch_size
    )


def whole_context_mlm_inference(
    full_text,
    sentence_target_pairs,
    tokenizer,
    lm_model,
    Top_K=20,
    batch_size=32,
    max_context_tokens=400,
    max_length=512,
    similarity_context_mode='whole',
):
    """
    Legacy adapter: convert (sentence, target, index) triples into WatermarkTarget
    objects and run document-level MLM batching.
    """
    targets: List[WatermarkTarget] = []
    for sent, target_word, index in sentence_target_pairs:
        # Approximate char offsets within the provided sentence string
        # (used when callers have not run extract_document_targets).
        tokens = list(nlp(sent))
        if index >= len(tokens):
            continue
        tok = tokens[index]
        if tok.text != target_word:
            continue
        targets.append(WatermarkTarget(
            sentence=sent,
            target=target_word,
            token_index=index,
            doc_token_index=index,
            char_start=tok.idx,
            char_end=tok.idx + len(tok.text),
            sentence_char_start=0,
            sentence_char_end=len(sent),
            spacy_pos=tok.pos_,
            spacy_tag=tok.tag_,
            sent_tokens=[t.text for t in tokens],
        ))

    return document_mlm_inference(
        full_text, targets, tokenizer, lm_model, Top_K, batch_size,
        max_context_tokens, max_length, similarity_context_mode,
        use_mask_only_lm_head=True,
    )

def _lexical_filter_candidates(target: WatermarkTarget, words: List[str]) -> Optional[List[str]]:
    """
    Inexpensive lexical filters before contextual spaCy POS.
    Uses WordNet validity/antonyms/semantic category rules; no spaCy calls.
    """
    filtered_words = []
    seen_words = set()
    target_lower = target.target.lower()
    # get_word_antonyms returns a cached frozenset of lowercase forms
    target_antonyms = get_word_antonyms(target.target)
    hardcoded = COMMON_ANTONYMS.get(target_lower, frozenset())

    INFERENCE_STATS['candidates_lexical_in'] += len(words)

    for word in words:
        word_lower = word.lower()
        if not word or word_lower in seen_words or word_lower == target_lower:
            continue
        seen_words.add(word_lower)

        if not is_valid_word(word):
            continue
        if word_lower in target_antonyms or word_lower in hardcoded:
            continue
        if target_lower in get_word_antonyms(word):
            continue
        if not _are_semantically_compatible(target.target, word):
            continue

        filtered_words.append(word)

    INFERENCE_STATS['candidates_after_lexical'] += len(filtered_words)
    return filtered_words if filtered_words else None


def _pos_compatible(target: WatermarkTarget, cand_pos: str, cand_tag: str, cand_morph: Dict[str, str]) -> bool:
    """
    Grammatical compatibility via coarse UPOS, detailed Penn tag, and morph features.
    """
    if not cand_pos or not cand_tag:
        return False
    # Coarse POS must match (NOUN/VERB/ADJ/ADV/...)
    if cand_pos != target.spacy_pos:
        return False
    # Detailed Penn tag: exact match preferred; allow same whitelist family if morph agrees
    if cand_tag == target.spacy_tag:
        return True
    if cand_tag not in DETAILED_POS_WHITELIST:
        return False
    # Morphological agreement on features relevant to this POS
    keys = _MORPH_KEYS_BY_POS.get(target.spacy_pos, ())
    if not keys:
        return False
    for key in keys:
        t_val = target.morph.get(key)
        c_val = cand_morph.get(key)
        if t_val and c_val and t_val != c_val:
            return False
    # Same coarse POS + morph OK, but require same tag prefix family (NN*/VB*/JJ*/RB*)
    if target.spacy_tag[:2] != cand_tag[:2]:
        return False
    return True


def _token_at_char_span(doc, start: int, end: int):
    """Find the spaCy token covering [start, end) in a sentence Doc."""
    for tok in doc:
        tok_end = tok.idx + len(tok.text)
        if tok.idx == start and tok_end == end:
            return tok
        if tok.idx <= start < tok_end:
            return tok
    return None


def _apply_contextual_pos_filter(filtered_results: Dict[Tuple, Dict[str, Any]]) -> Dict[Tuple, Dict[str, Any]]:
    """
    Batch contextual POS tagging for all lexically-filtered candidates in the document.
    Uses nlp_pos (no NER/parser) via nlp.pipe.
    """
    tasks = []  # (key, word, cand_sentence, rel_start, rel_end)
    for key, value in filtered_results.items():
        target: WatermarkTarget = value['target_meta']
        for word in value['filtered_words']:
            cand_sentence = _replace_target_in_sentence(target, word)
            rel_start = target.rel_char_start
            rel_end = rel_start + len(word)
            tasks.append((key, word, cand_sentence, rel_start, rel_end, target))

    if not tasks:
        return {}

    sentences = [t[2] for t in tasks]
    cand_docs = _nlp_pos_pipe(sentences, batch_size=64)

    accepted_by_key: Dict[Tuple, List[str]] = {}
    for (key, word, _sent, rel_start, rel_end, target), cand_doc in zip(tasks, cand_docs):
        tok = _token_at_char_span(cand_doc, rel_start, rel_end)
        if tok is None:
            continue
        cand_morph = _morph_dict(tok)
        if _pos_compatible(target, tok.pos_, tok.tag_, cand_morph):
            accepted_by_key.setdefault(key, []).append(word)
            INFERENCE_STATS['candidates_after_pos'] += 1

    out = {}
    for key, words in accepted_by_key.items():
        if len(words) < 2:
            continue
        prev = filtered_results[key]
        out[key] = {
            'filtered_words': words,
            'context': prev['context'],
            'target_meta': prev['target_meta'],
        }
    return out


def _filter_candidates_batch(target, words, scores, tokens, target_index):
    """
    Legacy per-target filter. Prefer _lexical_filter_candidates + _apply_contextual_pos_filter.
    If `target` is a WatermarkTarget, uses stored POS; otherwise builds a minimal target.
    """
    if isinstance(target, WatermarkTarget):
        meta = target
    else:
        # Legacy string target — tag once with POS-only pipe (no NLTK)
        tag, pos = get_word_pos_tags(target)
        meta = WatermarkTarget(
            sentence=" ".join(tokens) if tokens else target,
            target=target,
            token_index=target_index or 0,
            doc_token_index=target_index or 0,
            char_start=0,
            char_end=len(target),
            sentence_char_start=0,
            sentence_char_end=len(target),
            spacy_pos=pos,
            spacy_tag=tag,
            morph={},
            sent_tokens=list(tokens) if tokens else [target],
        )
    lexical = _lexical_filter_candidates(meta, words)
    if not lexical:
        return None
    tmp = {
        meta.key: {
            'filtered_words': lexical,
            'context': meta.sentence,
            'target_meta': meta,
        }
    }
    pos_filtered = _apply_contextual_pos_filter(tmp)
    result = pos_filtered.get(meta.key)
    return result['filtered_words'] if result else None

def _replace_target_in_sentence(target: WatermarkTarget, replacement: str) -> str:
    """Build a candidate sentence by replacing the target at its character span."""
    s = target.sentence
    return s[:target.rel_char_start] + replacement + s[target.rel_char_end:]


def _batch_similarity_scoring(batch_results, tokenizer, similarity_batch_size: Optional[int] = None):
    """
    Document-level batched BERTScore over all filtered candidates.

    Uses each target's original sentence (or stored context) as the reference and
    builds candidate texts via character-offset replacement (spaCy-aligned).
    One logical scoring pass per document; identical refs are grouped so each
    unique reference is encoded in its own scorer call with internal mini-batching.
    """
    similarity_tasks = []

    for key, value in batch_results.items():
        if value is None:
            continue

        if isinstance(value, dict):
            filtered_words = value.get('filtered_words')
            context = value.get('context')
            target_meta: Optional[WatermarkTarget] = value.get('target_meta')
        else:
            filtered_words = value
            context = None
            target_meta = None

        if not filtered_words:
            continue

        if target_meta is not None:
            sentence = target_meta.sentence
            target_word = target_meta.target
            if context is None:
                context = sentence
            result_key = target_meta.key
        else:
            sentence = key[0]
            target_word = key[1]
            if context is None:
                context = sentence
            result_key = key

        for word in filtered_words:
            if target_meta is not None:
                candidate_sentence = _replace_target_in_sentence(target_meta, word)
            else:
                candidate_sentence = sentence.replace(target_word, word, 1)

            if context == sentence:
                candidate_context = candidate_sentence
            elif sentence in context:
                candidate_context = context.replace(sentence, candidate_sentence, 1)
            else:
                candidate_context = context.replace(target_word, word, 1)

            similarity_tasks.append({
                'original_context': context,
                'candidate_full_context': candidate_context,
                'target_word': word,
                'context_key': result_key,
            })

    if not similarity_tasks:
        return {}

    try:
        candidates = [task['candidate_full_context'] for task in similarity_tasks]
        references = [task['original_context'] for task in similarity_tasks]
        similarity_scores = calc_scores_bert_batch(
            candidates, references, batch_size=similarity_batch_size
        )

        if not similarity_scores or all(score == 0.5 for score in similarity_scores):
            return {}

        final_results = {}
        for task, score in zip(similarity_tasks, similarity_scores):
            context_key = task['context_key']
            if context_key not in final_results:
                final_results[context_key] = []
            final_results[context_key].append((task['target_word'], score))

        for context_key in final_results:
            final_results[context_key].sort(key=lambda x: x[1], reverse=True)

        return final_results

    except Exception:
        return {}


def parallel_tournament_sampling(target_results, secret_key, m, c, h, alpha, target_meta_map=None):
    """
    Parallel tournament sampling for multiple targets.
    target_meta_map: optional dict key -> WatermarkTarget for spaCy left-context tokens.
    """
    results = {}
    target_meta_map = target_meta_map or {}

    if not target_results:
        return results

    def process_single_tournament(item):
        key, candidates = item
        if not candidates:
            return key, None

        alternatives = [alt[0] for alt in candidates]
        similarity = [alt[1] for alt in candidates]

        if not alternatives or not similarity:
            return key, None

        meta = target_meta_map.get(key)
        if meta is not None:
            # Primary path: spaCy sentence tokens from the shared document Doc.
            # Detector hashing uses this left-context list — keep spaCy tokenization
            # consistent with generation (do not mix NLTK here when meta exists).
            context_tokens = meta.sent_tokens
            index = meta.token_index
            target_word = meta.target
        else:
            # Legacy fallback only. NLTK word_tokenize is retained for callers that
            # never ran analyze_document(); changing this may desync detectors that
            # historically hashed NLTK tokens. Prefer passing target_meta_map.
            sentence, target_word, index = key[0], key[1], key[2]
            context_tokens = word_tokenize(sentence)

        left_context = context_tokens[max(0, index - h):index]

        from randomization import tournament_select_word
        randomized_word = tournament_select_word(
            target_word, alternatives, similarity,
            context=left_context, key=secret_key, m=m, c=c, alpha=alpha
        )

        return key, randomized_word

    max_workers = max(1, min(8, len(target_results)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_item = {
            executor.submit(process_single_tournament, item): item
            for item in target_results.items()
        }
        for future in as_completed(future_to_item):
            key, result = future.result()
            results[key] = result

    return results


def apply_replacements_by_char(text: str, replacements: List[Tuple[int, int, str, str]]) -> str:
    """
    Apply (char_start, char_end, target, replacement) edits right-to-left
    so earlier offsets stay valid.
    """
    out = text
    for char_start, char_end, target, replacement in sorted(
        replacements, key=lambda x: x[0], reverse=True
    ):
        if out[char_start:char_end] == target:
            out = out[:char_start] + replacement + out[char_end:]
    return out


def process_document(
    full_text: str,
    tokenizer,
    lm_model,
    Top_K,
    threshold,
    secret_key,
    m,
    c,
    h,
    alpha,
    batch_size=32,
    max_length=512,
    max_context_tokens=400,
    similarity_context_mode='sentence',
    mlm_batch_size: Optional[int] = None,
    similarity_batch_size: Optional[int] = None,
    use_mask_only_lm_head: bool = True,
    doc=None,
):
    """
    Document-level SafeSeal watermarking:
      one spaCy Doc pass -> length-bucketed MLM -> lexical + contextual POS filter
      -> one BERTScore pass -> tournament -> char-offset replacements.

    mlm_batch_size: GPU batch size for RoBERTa MLM (defaults to batch_size).
    similarity_batch_size: mini-batch size inside persistent BERTScorer.
    doc: optional precomputed spaCy Doc (avoids a second full-pipeline call).

    Returns (replacements, sampling_results, word_count).
    """
    replacements = []  # (char_start, char_end, target, replacement)
    sampling_results = []

    analysis = analyze_document(full_text, doc=doc)
    targets = analysis.targets
    if not targets:
        return replacements, sampling_results, analysis.word_count

    target_meta_map = {t.key: t for t in targets}
    effective_mlm_bs = batch_size if mlm_batch_size is None else mlm_batch_size
    if similarity_batch_size is not None:
        set_similarity_batch_size(similarity_batch_size)

    batch_results = document_mlm_inference(
        full_text, targets, tokenizer, lm_model, Top_K, effective_mlm_bs,
        max_context_tokens, max_length, similarity_context_mode,
        similarity_batch_size=similarity_batch_size,
        use_mask_only_lm_head=use_mask_only_lm_head,
    )

    filtered_results = {}
    for key, candidates in batch_results.items():
        if not candidates:
            continue
        threshold_candidates = [(word, score) for word, score in candidates if score >= threshold]
        if len(threshold_candidates) >= 2:
            filtered_results[key] = threshold_candidates

    tournament_results = parallel_tournament_sampling(
        filtered_results, secret_key, m, c, h, alpha, target_meta_map=target_meta_map
    )

    for key, randomized_word in tournament_results.items():
        if not randomized_word:
            continue
        meta = target_meta_map.get(key)
        if meta is None:
            continue

        alternatives = filtered_results.get(key, [])
        alternatives_list = [alt[0] for alt in alternatives]
        alternatives_with_similarity = [
            {"word": alt[0], "similarity": float(alt[1])} for alt in alternatives
        ]

        sampling_results.append({
            "word": meta.target,
            "char_start": meta.char_start,
            "char_end": meta.char_end,
            "token_index": meta.token_index,
            "sentence": meta.sentence,
            "alternatives": alternatives_list,
            "alternatives_with_similarity": alternatives_with_similarity,
            "randomized_word": randomized_word,
        })

        replacements.append((meta.char_start, meta.char_end, meta.target, randomized_word))

    return replacements, sampling_results, analysis.word_count


def whole_context_process_sentence(
    full_text, sentence, tokenizer, lm_model, Top_K, threshold, secret_key, m, c, h, alpha,
    output_name, batch_size=32, max_length=512, max_context_tokens=400, similarity_context_mode='whole',
):
    """
    Legacy sentence-level entry point. Prefer process_document() for full docs.
    Runs document-level batching restricted to targets found in `sentence`.
    """
    replacements = []
    sampling_results = []

    all_targets = extract_document_targets(sentence)
    if not all_targets:
        return replacements, sampling_results

    batch_results = document_mlm_inference(
        full_text if full_text else sentence,
        all_targets, tokenizer, lm_model, Top_K, batch_size,
        max_context_tokens, max_length, similarity_context_mode,
    )

    target_meta_map = {t.key: t for t in all_targets}

    filtered_results = {}
    for key, candidates in batch_results.items():
        if not candidates:
            continue
        threshold_candidates = [(word, score) for word, score in candidates if score >= threshold]
        if len(threshold_candidates) >= 2:
            filtered_results[key] = threshold_candidates

    tournament_results = parallel_tournament_sampling(
        filtered_results, secret_key, m, c, h, alpha, target_meta_map=target_meta_map
    )

    for key, randomized_word in tournament_results.items():
        if not randomized_word:
            continue
        meta = target_meta_map.get(key)
        if meta is None:
            continue
        alternatives = filtered_results.get(key, [])
        alternatives_list = [alt[0] for alt in alternatives]
        alternatives_with_similarity = [
            {"word": alt[0], "similarity": float(alt[1])} for alt in alternatives
        ]
        sampling_results.append({
            "word": meta.target,
            "alternatives": alternatives_list,
            "alternatives_with_similarity": alternatives_with_similarity,
            "randomized_word": randomized_word,
        })
        # Legacy return: sentence-local token index for apply_replacements
        replacements.append((meta.token_index, meta.target, randomized_word))

    return replacements, sampling_results


# Legacy function for compatibility
def look_up(sentence, target, index, tokenizer, lm_model, Top_K=20, threshold=0.75):
    """Legacy single-target lookup function for compatibility."""
    results = batch_mlm_inference([(sentence, target, index)], tokenizer, lm_model, Top_K)
    for key, value in results.items():
        if key[0] == sentence and key[1] == target and key[2] == index:
            return value
    return None


def batch_mlm_inference(sentence_target_pairs, tokenizer, lm_model, Top_K=20):
    """Legacy batch MLM inference function for compatibility."""
    return whole_context_mlm_inference(
        "", sentence_target_pairs, tokenizer, lm_model, Top_K, similarity_context_mode='sentence'
    )


def batch_look_up(sentence_target_pairs, tokenizer, lm_model, Top_K=20, threshold=0.75, max_workers=4):
    """Optimized batch lookup using the new batch MLM inference."""
    return batch_mlm_inference(sentence_target_pairs, tokenizer, lm_model, Top_K)
