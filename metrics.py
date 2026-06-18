import json
import math
import re
from typing import Dict, Any, List

from langchain_core.messages import HumanMessage
from sentence_transformers import CrossEncoder
from error_utils import user_friendly_error

# NLI Model for groundedness verification (loaded once at module level)
_nli_model = None

_GENERIC_CLAIM_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "these", "those", "there",
    "internal", "policy", "context", "knowledge", "base", "information", "answer",
    "provided", "mentions", "mention", "mentioned", "contain", "contains", "containing",
    "found", "not", "does", "doesnt", "did", "didnt", "any", "about", "related",
    "employees", "employee", "rules", "regulations", "summary", "reasoning", "evidence",
}

_ABSENCE_PATTERNS = [
    r"\bnot found\b",
    r"\bno information\b",
    r"\bnot mention(?:ed)?\b",
    r"\bdoes not contain\b",
    r"\bdoesn't contain\b",
    r"\blacks? information\b",
    r"\bnot available\b",
]

_ENTAILMENT_PROB_THRESHOLD = 0.45
_ENTAILMENT_MARGIN_THRESHOLD = 0.03
_CLAIM_SCORE_THRESHOLD = 0.22
_MAX_CONTRADICTION_ALLOWED = 0.92

def _get_nli_model():
    """Lazy-load NLI model on first use."""
    global _nli_model
    if _nli_model is None:
        _nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-base")
    return _nli_model


def _clean_json_text(raw: str) -> str:
    return re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()


def _safe_json_load(raw: str) -> Dict[str, Any]:
    text = _clean_json_text(raw)
    return json.loads(text)


def _normalize_claim_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"^[\-\*\d\.)\s]+", "", text)
    return text


def _extract_json_answer_text(answer: str) -> str:
    """Extract claim-bearing text from structured JSON answer payloads."""
    try:
        parsed = _safe_json_load(answer)
    except Exception:  # noqa: BLE001
        return answer

    if not isinstance(parsed, dict):
        return answer

    fields = []
    for key in ("answer", "reasoning_summary", "reasoning_summary_educational", "limitations"):
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            fields.append(value.strip())

    evidence = parsed.get("evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, dict):
                ref = item.get("reference")
                if isinstance(ref, str) and ref.strip():
                    fields.append(ref.strip())

    return "\n".join(fields) if fields else answer


def _is_absence_claim(claim: str) -> bool:
    claim_l = claim.lower()
    return any(re.search(pattern, claim_l) for pattern in _ABSENCE_PATTERNS)


def _claim_topic_tokens(claim: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z]{4,}", claim.lower())
    filtered = [tok for tok in tokens if tok not in _GENERIC_CLAIM_STOPWORDS]
    return list(dict.fromkeys(filtered))


def _topic_presence_in_docs(topic_tokens: List[str], rag_docs: List[Dict[str, Any]]) -> bool:
    if not topic_tokens:
        return False
    corpus = " ".join(str(doc.get("content", "")).lower() for doc in rag_docs)
    return any(token in corpus for token in topic_tokens)


def _softmax_triplet(logits: List[float]) -> List[float]:
    max_logit = max(logits)
    exps = [math.exp(val - max_logit) for val in logits]
    denom = sum(exps)
    if denom <= 0:
        return [0.0, 0.0, 0.0]
    return [val / denom for val in exps]


def _extract_atomic_claims(llm, answer: str) -> List[str]:
    answer_for_extraction = _extract_json_answer_text(answer)
    extraction_prompt = (
        "Extract atomic, verifiable factual claims from the answer. "
        "Return ONLY valid JSON with this schema:\n"
        '{"claims": ["claim 1", "claim 2"]}\n'
        "Rules:\n"
        "- Include only factual claims that can be checked against evidence.\n"
        "- Split compound statements into separate claims.\n"
        "- Exclude style text, opinions, greetings, and uncertainty fillers.\n"
        "- Exclude meta statements like 'the context does not contain information' unless tied to a specific topic.\n"
        "- Deduplicate semantically identical claims.\n"
        f"Answer:\n{answer_for_extraction}"
    )
    result = llm.invoke([HumanMessage(content=extraction_prompt)])
    content = result.content if hasattr(result, "content") else str(result)

    try:
        parsed = _safe_json_load(content)
        claims = parsed.get("claims", [])
        if not isinstance(claims, list):
            return []
        cleaned = []
        seen = set()
        for item in claims:
            claim = _normalize_claim_text(str(item))
            key = claim.lower()
            if claim and key not in seen:
                cleaned.append(claim)
                seen.add(key)
        print(f"[DEBUG CLAIMS] Extracted {len(cleaned)} claims from answer")
        for i, claim in enumerate(cleaned):
            print(f"  [{i+1}] {claim[:100]}")
        return cleaned
    except Exception:  # noqa: BLE001
        # Fallback: sentence-level split when claim JSON extraction fails.
        parts = re.split(r"(?<=[.!?])\s+", answer_for_extraction.strip())
        claims = []
        seen = set()
        for part in parts:
            claim = _normalize_claim_text(part)
            key = claim.lower()
            if len(claim) >= 25 and key not in seen:
                claims.append(claim)
                seen.add(key)
        print(f"[DEBUG CLAIMS FALLBACK] Extracted {len(claims)} claims via fallback")
        for i, claim in enumerate(claims):
            print(f"  [{i+1}] {claim[:100]}")
        return claims


def _evaluate_claim_support(llm, claim: str, rag_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluate claim support using NLI (Natural Language Inference).
    Uses a pretrained cross-encoder to determine entailment between claim and retrieved chunks.
    """
    nli_model = _get_nli_model()
    
    # Build list of premises (chunks) for NLI
    premises = []
    chunk_refs = []
    for idx, doc in enumerate(rag_docs, 1):
        meta = doc.get("metadata", {}) or {}
        ref = meta.get("page_label") or meta.get("source_file") or f"chunk_{idx}"
        chunk_refs.append((idx, ref))
        content = doc.get("content", "")
        premises.append(content)
        print(f"[DEBUG RAG_DOC {idx}] {content[:150]}...")
    
    print(f"[DEBUG NLI] Evaluating claim against {len(premises)} chunks")
    print(f"[DEBUG CLAIM] {claim[:150]}")
    
    # Run NLI on all chunk-claim pairs
    # Premise is the chunk, hypothesis is the claim
    pairs = [[premise, claim] for premise in premises]
    scores = nli_model.predict(pairs)

    # scores is Nx3 logits with label order from model config:
    # 0=contradiction, 1=entailment, 2=neutral
    best_entailment_prob = 0.0
    best_margin = -1.0
    best_chunk_idx = 0
    best_chunk_ref = ""
    best_evidence_quote = ""

    entailment_probs: List[float] = []
    contradiction_probs: List[float] = []
    support_votes = 0

    for score_row, (chunk_idx, chunk_ref), premise in zip(scores, chunk_refs, premises):
        contradiction_logit = float(score_row[0])
        entailment_logit = float(score_row[1])
        neutral_logit = float(score_row[2])

        contradiction_prob, entailment_prob, neutral_prob = _softmax_triplet(
            [contradiction_logit, entailment_logit, neutral_logit]
        )
        margin = entailment_prob - contradiction_prob

        entailment_probs.append(entailment_prob)
        contradiction_probs.append(contradiction_prob)

        if entailment_prob >= _ENTAILMENT_PROB_THRESHOLD and margin >= _ENTAILMENT_MARGIN_THRESHOLD:
            support_votes += 1

        print(
            "  Chunk "
            f"{chunk_idx}: entail_logit={entailment_logit:.4f}, neutral_logit={neutral_logit:.4f}, "
            f"contradict_logit={contradiction_logit:.4f}, entail_prob={entailment_prob:.4f}, "
            f"contradict_prob={contradiction_prob:.4f}, margin={margin:.4f}"
        )

        if margin > best_margin:
            best_margin = margin
            best_entailment_prob = entailment_prob
            best_chunk_idx = chunk_idx
            best_chunk_ref = chunk_ref
            best_evidence_quote = premise[:200]

    sorted_ent = sorted(entailment_probs, reverse=True)
    top_k = sorted_ent[: min(2, len(sorted_ent))]
    avg_top_ent = (sum(top_k) / len(top_k)) if top_k else 0.0
    max_contradiction = max(contradiction_probs) if contradiction_probs else 1.0
    vote_ratio = support_votes / len(premises) if premises else 0.0

    claim_score = (
        (0.45 * best_entailment_prob)
        + (0.25 * avg_top_ent)
        + (0.30 * vote_ratio)
        - (0.30 * max_contradiction)
    )
    claim_score = max(0.0, min(1.0, claim_score))

    is_absence = _is_absence_claim(claim)
    if is_absence:
        topic_tokens = _claim_topic_tokens(claim)
        topic_present = _topic_presence_in_docs(topic_tokens, rag_docs)
        supported = (
            not topic_present
            and best_entailment_prob >= 0.45
            and max_contradiction <= 0.65
        )
        reason = (
            "absence_claim_supported"
            if supported
            else f"absence_claim_rejected(topic_present={topic_present},max_contra={max_contradiction:.3f})"
        )
    else:
        supported = (
            best_entailment_prob >= _ENTAILMENT_PROB_THRESHOLD
            and best_margin >= _ENTAILMENT_MARGIN_THRESHOLD
            and claim_score >= _CLAIM_SCORE_THRESHOLD
            and max_contradiction <= _MAX_CONTRADICTION_ALLOWED
        )
        reason = (
            f"nli_prob={best_entailment_prob:.3f},margin={best_margin:.3f},score={claim_score:.3f}"
            if supported
            else f"nli_rejected(prob={best_entailment_prob:.3f},margin={best_margin:.3f},score={claim_score:.3f},contra={max_contradiction:.3f})"
        )

    print(
        f"[DEBUG RESULT] best_prob={best_entailment_prob:.4f}, best_margin={best_margin:.4f}, "
        f"score={claim_score:.4f}, max_contra={max_contradiction:.4f} -> supported={supported}"
    )
    
    return {
        "claim": claim,
        "supported": supported,
        "contradicted": max_contradiction > 0.70,
        "evidence_chunk": best_chunk_idx if supported else 0,
        "evidence_quote": best_evidence_quote if supported else "",
        "reason": reason,
    }


def groundedness_claim_support(llm, answer: str, rag_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    print(f"\n[DEBUG GROUNDEDNESS START]")
    print(f"Answer: {answer[:200]}")
    print(f"RAG docs count: {len(rag_docs)}")
    
    claims = _extract_atomic_claims(llm, answer)
    total_claims = len(claims)

    if not rag_docs or total_claims == 0:
        print(f"[DEBUG GROUNDEDNESS] No docs or claims, returning 0.0")
        return {
            "groundedness": 0.0,
            "groundedness_formula": "supported_claims/total_claims",
            "groundedness_method": "nli_entailment",
        }

    details = [_evaluate_claim_support(llm, claim, rag_docs) for claim in claims]
    supported_claims = sum(1 for item in details if item.get("supported", False))
    groundedness = round(supported_claims / total_claims, 3)
    
    print(f"[DEBUG GROUNDEDNESS END] {supported_claims}/{total_claims} claims supported -> groundedness={groundedness}\n")

    return {
        "groundedness": groundedness,
        "groundedness_formula": "supported_claims/total_claims",
        "groundedness_method": "nli_entailment",
    }


def llm_rubric_scores(llm, question: str, answer: str) -> Dict[str, float]:
    rubric_prompt = (
        "You are evaluating an educational RAG answer. "
        "Respond with ONLY this exact JSON format, no other text, no markdown fences:\n"
        '{"completeness": 0.0, "clarity": 0.0}\n'
        "Replace the 0.0 values with scores from 0 to 1. "
        "completeness measures whether the answer fully addresses the question. "
        "clarity measures readability and structure of the answer.\n"
        f"Question: {question}\nAnswer: {answer}"
    )
    try:
        result = llm.invoke([HumanMessage(content=rubric_prompt)])
    except Exception as exc:  # noqa: BLE001
        # Keep the app responsive when provider quotas are hit.
        print(f"[WARN RUBRIC] {user_friendly_error(exc, stage='rubric_scoring')}")
        return {"completeness": 0.0, "clarity": 0.0}

    content = result.content if hasattr(result, "content") else str(result)

    # Step 1: strip markdown fences if present
    content_clean = re.sub(r"```(?:json)?\s*|\s*```", "", content).strip()

    # Step 2: attempt strict JSON parse
    try:
        parsed = json.loads(content_clean)
        return {
            "completeness": round(min(1.0, float(parsed.get("completeness", 0.0))), 3),
            "clarity": round(min(1.0, float(parsed.get("clarity", 0.0))), 3),
        }
    except Exception:  # noqa: BLE001
        pass

    # Step 3: regex fallback — extract numbers from prose response
    completeness_match = re.search(r'"?completeness"?\s*[:=]\s*([0-9.]+)', content_clean, re.IGNORECASE)
    clarity_match = re.search(r'"?clarity"?\s*[:=]\s*([0-9.]+)', content_clean, re.IGNORECASE)

    if completeness_match and clarity_match:
        return {
            "completeness": round(min(1.0, float(completeness_match.group(1))), 3),
            "clarity": round(min(1.0, float(clarity_match.group(1))), 3),
        }

    # Step 4: genuine parse failure
    return {"completeness": 0.0, "clarity": 0.0}
