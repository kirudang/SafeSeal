
import hmac
import hashlib
import math
from typing import List, Tuple

def _softmax(xs: List[float], alpha: float = 1.0) -> List[float]:
    # Temperature-scaled softmax normalized to sum 1
    if not xs:
        return []
    # subtract max for numerical stability
    m = max(xs)
    zs = [math.exp(alpha * (x - m)) for x in xs]
    s = sum(zs)
    return [z / s for z in zs]

def _hash_bytes(key: str, payload: str) -> bytes:
    return hmac.new(key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).digest()

def _hash_to_uniform01(key: str, payload: str) -> float:
    # Map 8 bytes to [0,1) as a 64-bit integer / 2**64
    b = _hash_bytes(key, payload)[:8]
    n = int.from_bytes(b, "big", signed=False)
    return n / 2**64

def _ctx_str(context: List[str]) -> str:
    # Use last token (you can widen to last-4 if you like)
    toks = (context or [])
    return " ".join(toks[-1:]).lower()

def _per_round_score(key: str, ctx: str, candidate: str, round_idx: int) -> int:
    # Deterministic "random" score following Bernoulli(0.5): 0 or 1
    payload = f"score::{ctx}::{candidate}::r{round_idx}"
    uniform_score = _hash_to_uniform01(key, payload)
    # Convert uniform [0,1) to Bernoulli(0.5): 0 if < 0.5, 1 if >= 0.5
    return 1 if uniform_score >= 0.5 else 0

def _sample_categorical_from_uniform(u: float, probs: List[float]) -> int:
    # Inverse-CDF sampling from probs using a uniform u in [0,1)
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if u < c:
            return i
    return len(probs) - 1  # fallback on last due to float sums

def _draw_M_candidates(key: str, ctx: str, probs: List[float], K: int, c: int, m: int) -> List[int]:
    """
    Draw M = c^m candidates (indices 0..K-1) with replacement from probs,
    using a deterministic stream of uniforms keyed by (key, ctx).
    """
    M = c ** m
    picks = []
    for draw_idx in range(M):
        u = _hash_to_uniform01(key, f"draw::{ctx}::m{m}::c{c}::i{draw_idx}")
        j = _sample_categorical_from_uniform(u, probs)
        picks.append(j)
    return picks

def _run_tournament_round(
    key: str,
    ctx: str,
    picks: List[int],
    candidates: List[str],
    round_idx: int,
    group_size: int,
) -> List[int]:
    """
    Split 'picks' into consecutive groups of size 'group_size'.
    For each group, select the winner = argmax per-round-score;
    tie-break deterministically.
    Returns the list of winning indices (into candidates list).
    """
    assert len(picks) % group_size == 0, "Group partition must divide evenly."
    winners = []
    
    for g in range(0, len(picks), group_size):
        group = picks[g:g+group_size]  # indices into candidates list
        group_num = g // group_size + 1
        
        # Compute per-round scores
        scored: List[Tuple[int, int]] = []
        for idx in group:
            cand = candidates[idx]
            s = _per_round_score(key, ctx, cand, round_idx)
            scored.append((s, idx))
        
        # Find max score; tie-break with a deterministic secondary key
        max_s = max(s for s, _ in scored)
        tied = [idx for (s, idx) in scored if s == max_s]
        
        if len(tied) == 1:
            winner_idx = tied[0]
            winners.append(winner_idx)
        else:
            # Random tie-breaker: pick one randomly from tied candidates
            import random
            # Create a more robust seed by combining key, context, round, and group info
            seed_string = f"{key}:{ctx}:r{round_idx}:g{group_num}"
            # Convert string to integer seed using a more reliable method
            seed_value = sum(ord(c) * (i + 1) for i, c in enumerate(seed_string))
            random.seed(seed_value)
            winner_idx = random.choice(tied)
            random.seed()  # Reset seed to avoid affecting other random operations
            winners.append(winner_idx)
    
    return winners

def _show_score_matrix(key: str, ctx: str, candidates: List[str], m: int):
    """
    Display the complete score matrix for all candidates across all rounds.
    Each candidate gets a Bernoulli(0.5) score for each round.
    """
    pass

def tournament_randomize(
    original: str,
    alternatives: List[str],
    similarity: List[float],
    context: List[str],
    key: str,
    m: int = 2,
    c: int = 2,
    alpha: float = 1.0,
) -> int:
    """
    Tournament sampling among alternatives only (K = len(alternatives)).
    Returns the WINNER INDEX (0..K-1) into 'alternatives'.

    Steps:
      1) softmax(similarity, alpha) -> probs over alternatives
      2) build per-round scores for each candidate via HMAC (on the fly)
      3) Round 1: draw M = c^m picks from probs; group into size c; pick per-group winners by scores of round 1
      4) Next rounds: group winners into size c; pick winners using that round's scores
      5) Repeat until one winner remains
    """
    assert len(alternatives) == len(similarity) > 0, "Need at least one alternative with a similarity score."
    assert m >= 1, "Tournament rounds m must be >= 1"
    assert c >= 2, "Number of competitors per match c must be >= 2"

    K = len(alternatives)
    ctx = _ctx_str(context)
    probs = _softmax(similarity, alpha=alpha)

    # First round: M = c^m draws from probs
    picks = _draw_M_candidates(key, ctx, probs, K, c, m)  # indices 0..K-1 into alternatives
    
    # We treat 'candidates' as the alternatives list; indices map directly
    candidates = alternatives
    
    # Show the complete score matrix for all candidates across all rounds
    _show_score_matrix(key, ctx, candidates, m)

    # Run m rounds. Each round groups current list into blocks of size c,
    # picks one per group using per-round scores.
    current = picks
    for r in range(1, m + 1):
        # group_size is now c instead of K
        current = _run_tournament_round(
            key=key,
            ctx=ctx,
            picks=current,
            candidates=candidates,
            round_idx=r,
            group_size=c,
        )
        # After each round, the number of survivors shrinks by factor c.
        # After m rounds, we must have exactly one winner.
    assert len(current) == 1, f"Expected a single winner after {m} rounds, got {len(current)}"
    
    final_winner_idx = current[0]
    return final_winner_idx

# Convenience wrapper that returns the selected word
def tournament_select_word(
    original: str,
    alternatives: List[str],
    similarity: List[float],
    context: List[str],
    key: str,
    m: int = 2,
    c: int = 2,
    alpha: float = 1.0,
) -> str:
    idx = tournament_randomize(original, alternatives, similarity, context, key, m, c, alpha)
    return alternatives[idx]




