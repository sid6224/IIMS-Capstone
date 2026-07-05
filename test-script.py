#!/usr/bin/env python3
"""
Standalone QA harness to bypass Streamlit and test RAG behavior end-to-end.

What this script does:
1. Mimics Streamlit UI combinations as explicit test cases.
2. Runs each case through the real backend path:
   DocumentLoader -> VectorStore -> RAGChain.query(...)
3. Produces detailed per-case outputs and aggregate diagnostics.
4. Adds "reality checks" to catch metric/answer mismatches.

Outputs:
- logs/test_results_detailed.json
- logs/test_results_summary.csv
- logs/test_results_validation.csv

Usage examples:
  python test-script.py
  python test-script.py --doc HR-Policy-Manual-2023.pdf
  python test-script.py --questions-file my_questions.txt --k 4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import signal
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

from document_loader import DocumentLoader
from vector_store import VectorStore
from llm_chain import RAGChain
from error_utils import (
    extract_retry_after_seconds,
    is_rate_limit_or_quota_error,
    user_friendly_error,
)


TECHNIQUES = [
    "zero_shot",
    "few_shot",
    "chain_of_thought",
    "negative_prompting",
    "structured_output",
]

NOT_FOUND_PATTERNS = [
    r"information\s+not\s+found",
    r"no\s+specific\s+policy",
    r"not\s+available\s+in\s+the\s+provided\s+context",
    r"does\s+not\s+mention",
    r"cannot\s+find",
    r"not\s+in\s+the\s+context",
]

ERROR_PATTERNS = {
    "RATE_LIMIT_OR_QUOTA": [
        r"\b429\b",
        r"rate\s*limit",
        r"quota\s*exceeded",
        r"too\s*many\s*requests",
    ],
    "CONNECTION_REFUSED": [
        r"connection\s*refused",
        r"\berrno\s*61\b",
        r"failed\s*to\s*establish\s*a\s*new\s*connection",
    ],
    "TIMEOUT": [
        r"timed?\s*out",
        r"timeout",
    ],
    "AUTH_ERROR": [
        r"unauthorized",
        r"forbidden",
        r"invalid\s*api\s*key",
        r"api\s*key\s*not\s*set",
        r"authentication",
    ],
    "MODEL_NOT_FOUND": [
        r"model\s*not\s*found",
        r"unknown\s*model",
        r"does\s*not\s*exist",
    ],
}

MAX_QUERY_RETRIES = 2
RETRY_BACKOFF_SECONDS = [30, 90]
TIMEOUT_RETRY_BACKOFF_SECONDS = [10, 20]


class StageProbe:
    def __init__(self, heartbeat_seconds: int = 15):
        self.heartbeat_seconds = heartbeat_seconds
        self._lock = threading.Lock()
        self._stats: Dict[str, Dict[str, float]] = {}
        self._active: Dict[str, Tuple[float, str]] = {}
        self._last_event = "startup"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def begin(self, stage: str, detail: str = "") -> float:
        started = time.time()
        with self._lock:
            self._active[stage] = (started, detail)
            self._last_event = f"started {stage}"
        print(f"[STAGE START] {stage}{self._fmt_detail(detail)}")
        return started

    def end(self, stage: str, started: float, detail: str = "") -> None:
        elapsed_ms = int((time.time() - started) * 1000)
        with self._lock:
            bucket = self._stats.setdefault(
                stage,
                {"calls": 0.0, "total_ms": 0.0, "max_ms": 0.0, "last_ms": 0.0},
            )
            bucket["calls"] += 1
            bucket["total_ms"] += elapsed_ms
            bucket["max_ms"] = max(bucket["max_ms"], elapsed_ms)
            bucket["last_ms"] = elapsed_ms
            self._active.pop(stage, None)
            self._last_event = f"finished {stage} in {elapsed_ms} ms"
        print(f"[STAGE END] {stage} ({elapsed_ms} ms){self._fmt_detail(detail)}")

    def note(self, message: str) -> None:
        with self._lock:
            self._last_event = message
        print(f"[NOTE] {message}")

    def start_heartbeat(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._heartbeat_loop, name="stage-probe-heartbeat", daemon=True)
        self._thread.start()

    def stop_heartbeat(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def print_summary(self, title: str) -> None:
        print(f"\n===== {title} =====")
        with self._lock:
            items = sorted(self._stats.items())
        if not items:
            print("[SUMMARY] no stage data captured")
            return
        for stage, stat in items:
            calls = int(stat["calls"])
            total_ms = int(stat["total_ms"])
            avg_ms = int(total_ms / calls) if calls else 0
            max_ms = int(stat["max_ms"])
            last_ms = int(stat["last_ms"])
            print(
                f"[SUMMARY] {stage}: calls={calls} total_ms={total_ms} avg_ms={avg_ms} "
                f"max_ms={max_ms} last_ms={last_ms}"
            )

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_seconds):
            with self._lock:
                active = dict(self._active)
                last_event = self._last_event
            if active:
                parts = []
                now = time.time()
                for stage, (started, detail) in sorted(active.items()):
                    elapsed = int(now - started)
                    parts.append(f"{stage}:elapsed_s={elapsed}{self._fmt_detail(detail)}")
                print(f"[HEARTBEAT] active_stages={' | '.join(parts)}")
            else:
                print(f"[HEARTBEAT] idle last_event={last_event}")

    def _fmt_detail(self, detail: str) -> str:
        return f" :: {detail}" if detail else ""


_DEBUG_HOOKS_INSTALLED = False


def install_stage_debug_hooks(probe: StageProbe) -> None:
    global _DEBUG_HOOKS_INSTALLED
    if _DEBUG_HOOKS_INSTALLED:
        return

    from docling.document_converter import DocumentConverter
    from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline, ThreadedPipelineStage
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface.embeddings.huggingface import HuggingFaceEmbeddings

    logging.getLogger("docling").setLevel(logging.DEBUG)

    original_convert = DocumentConverter.convert

    def debug_convert(self, source, *args, **kwargs):
        token = probe.begin("docling.convert", detail=str(source))
        try:
            return original_convert(self, source, *args, **kwargs)
        finally:
            probe.end("docling.convert", token, detail=str(source))

    DocumentConverter.convert = debug_convert

    original_build_document = StandardPdfPipeline._build_document

    def debug_build_document(self, conv_res):
        try:
            expected = self._get_expected_page_nos(conv_res)
            detail = f"pages={len(expected)}"
        except Exception:
            detail = "pages=unknown"
        token = probe.begin("docling.pipeline.build_document", detail=detail)
        try:
            return original_build_document(self, conv_res)
        finally:
            probe.end("docling.pipeline.build_document", token, detail=detail)

    StandardPdfPipeline._build_document = debug_build_document

    original_process_batch = ThreadedPipelineStage._process_batch

    def debug_process_batch(self, batch):
        if not batch:
            return original_process_batch(self, batch)
        page_nos = [str(getattr(item, "page_no", "?")) for item in batch[:5]]
        suffix = "..." if len(batch) > 5 else ""
        detail = f"items={len(batch)} pages={','.join(page_nos)}{suffix}"
        token = probe.begin(f"docling.stage.{self.name}", detail=detail)
        try:
            return original_process_batch(self, batch)
        finally:
            probe.end(f"docling.stage.{self.name}", token, detail=detail)

    ThreadedPipelineStage._process_batch = debug_process_batch

    original_embed_documents = HuggingFaceEmbeddings.embed_documents

    def debug_embed_documents(self, texts):
        total_chars = sum(len(text) for text in texts)
        detail = f"chunks={len(texts)} chars={total_chars}"
        token = probe.begin("embeddings.embed_documents", detail=detail)
        try:
            return original_embed_documents(self, texts)
        finally:
            probe.end("embeddings.embed_documents", token, detail=detail)

    HuggingFaceEmbeddings.embed_documents = debug_embed_documents

    original_faiss_from_documents = FAISS.from_documents

    @classmethod
    def debug_faiss_from_documents(cls, documents, embedding, **kwargs):
        total_chars = sum(len(getattr(doc, "page_content", "")) for doc in documents)
        detail = f"docs={len(documents)} chars={total_chars}"
        token = probe.begin("faiss.from_documents", detail=detail)
        try:
            return original_faiss_from_documents.__func__(cls, documents, embedding, **kwargs)
        finally:
            probe.end("faiss.from_documents", token, detail=detail)

    FAISS.from_documents = debug_faiss_from_documents

    _DEBUG_HOOKS_INSTALLED = True


class QueryTimeoutError(TimeoutError):
    """Raised when a single query exceeds the configured execution deadline."""


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


@dataclass
class TestCase:
    case_id: str
    description: str
    compare_all: bool
    technique: str | None
    question: str
    with_history: bool
    history: List[Dict[str, str]]


@dataclass
class CaseResult:
    case_id: str
    description: str
    compare_all: bool
    technique: str
    question: str
    status: str
    error_type: str
    error_stage: str
    error: str
    error_trace: str
    answer: str
    rag_confidence: float
    groundedness: float
    completeness: float
    clarity: float
    latency_ms: int
    retrieved_count: int
    retrieved_topic_present: bool
    corpus_topic_present: bool
    answer_says_not_found: bool
    answer_mentions_topic: bool
    contradiction_flag: bool
    groundedness_suspicious_high: bool
    groundedness_suspicious_low: bool


def _classify_error(error_text: str) -> str:
    text = (error_text or "").lower()
    for label, patterns in ERROR_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return label
    return "OTHER"


def _mask_key(raw: str) -> str:
    if not raw:
        return ""
    if len(raw) <= 8:
        return "***"
    return f"{raw[:4]}...{raw[-4:]}"


def _provider_snapshot() -> Dict[str, Any]:
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    return {
        "llm_provider": provider,
        "groq_model": os.getenv("GROQ_MODEL", ""),
        "ollama_model": os.getenv("OLLAMA_MODEL", ""),
        "groq_api_key_present": bool(os.getenv("GROQ_API_KEY", "")),
        "groq_api_key_masked": _mask_key(os.getenv("GROQ_API_KEY", "")),
    }


def _load_questions_from_file(path: Path) -> List[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def _default_questions() -> List[str]:
    # Includes user-reported failure and additional in/out-of-domain probes.
    return [
        "summarize all policies around housing for employees",
        "what are the employee housing rules and regulations?",
        "summarize medical insurance policy for employees",
        "what are the reimbursement rules in the policy manual?",
        "what is the policy on lunar mining allowances for employees?",
    ]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _keyword_tokens(question: str) -> List[str]:
    stop = {
        "the", "is", "are", "for", "and", "all", "what", "around", "about",
        "policy", "policies", "summarize", "rules", "regulations", "employees", "employee",
    }
    words = re.findall(r"[a-zA-Z]{3,}", question.lower())
    return [w for w in words if w not in stop]


def _contains_topic(text: str, question: str) -> bool:
    text_n = _normalize(text)
    tokens = _keyword_tokens(question)
    if not tokens:
        return False
    hits = sum(1 for t in tokens if t in text_n)
    # At least one topic token hit indicates weak topical presence;
    # two hits indicates stronger presence.
    return hits >= 1


def _answer_says_not_found(answer: str) -> bool:
    ans = _normalize(answer)
    return any(re.search(p, ans) for p in NOT_FOUND_PATTERNS)


def _answer_mentions_topic(answer: str, question: str) -> bool:
    return _contains_topic(answer, question)


def _collect_corpus_stats(chunks: List[Any], question: str) -> bool:
    combined = "\n".join(getattr(c, "page_content", "") for c in chunks)
    return _contains_topic(combined, question)


def _collect_retrieval_stats(source_docs: List[Any], question: str) -> bool:
    combined = "\n".join(getattr(d, "page_content", "") for d in source_docs)
    return _contains_topic(combined, question)


def _build_test_cases(questions: List[str]) -> List[TestCase]:
    cases: List[TestCase] = []

    # Single-technique cases (Streamlit compare_all=False + selected technique)
    idx = 1
    for q in questions:
        for t in TECHNIQUES:
            cases.append(
                TestCase(
                    case_id=f"S{idx:03d}",
                    description="single-technique question",
                    compare_all=False,
                    technique=t,
                    question=q,
                    with_history=False,
                    history=[],
                )
            )
            idx += 1

    # Compare-all cases (Streamlit compare_all=True)
    for q in questions:
        cases.append(
            TestCase(
                case_id=f"C{idx:03d}",
                description="compare-all question",
                compare_all=True,
                technique=None,
                question=q,
                with_history=False,
                history=[],
            )
        )
        idx += 1

    # Follow-up conversation cases (history included)
    follow_up_seed = [
        {"role": "human", "content": "What is covered in the policy manual?"},
        {"role": "assistant", "content": "The manual covers multiple employee policies."},
    ]
    for q in questions[:3]:
        cases.append(
            TestCase(
                case_id=f"H{idx:03d}",
                description="single-technique with conversation history",
                compare_all=False,
                technique="zero_shot",
                question=q,
                with_history=True,
                history=follow_up_seed,
            )
        )
        idx += 1

    return cases


def _validate_case(
    question: str,
    answer: str,
    source_docs: List[Any],
    all_chunks: List[Any],
    metrics: Dict[str, Any],
) -> Dict[str, bool]:
    corpus_topic_present = _collect_corpus_stats(all_chunks, question)
    retrieved_topic_present = _collect_retrieval_stats(source_docs, question)
    says_not_found = _answer_says_not_found(answer)
    mentions_topic = _answer_mentions_topic(answer, question)

    groundedness = float(metrics.get("groundedness", 0.0) or 0.0)

    # Contradiction: answer says "not found" while corpus+retrieval show topic presence.
    contradiction_flag = bool(says_not_found and corpus_topic_present and retrieved_topic_present)

    # Suspicious high groundedness: highly grounded score despite contradiction pattern.
    groundedness_suspicious_high = bool(contradiction_flag and groundedness >= 0.8)

    # Suspicious low groundedness: answer appears topical and retrieval is topical,
    # but groundedness is near zero.
    groundedness_suspicious_low = bool((not says_not_found) and mentions_topic and retrieved_topic_present and groundedness <= 0.1)

    return {
        "retrieved_topic_present": retrieved_topic_present,
        "corpus_topic_present": corpus_topic_present,
        "answer_says_not_found": says_not_found,
        "answer_mentions_topic": mentions_topic,
        "contradiction_flag": contradiction_flag,
        "groundedness_suspicious_high": groundedness_suspicious_high,
        "groundedness_suspicious_low": groundedness_suspicious_low,
    }


def _run_single_query(
    chain: RAGChain,
    question: str,
    technique: str,
    history: List[Dict[str, str]],
) -> Dict[str, Any]:
    return chain.query(question, conversation_history=history, technique=technique)


def _run_single_query_with_timeout(
    chain: RAGChain,
    question: str,
    technique: str,
    history: List[Dict[str, str]],
    timeout_seconds: int,
) -> Dict[str, Any]:
    # POSIX timer guard ensures a single stalled request cannot block the whole suite.
    if timeout_seconds <= 0 or os.name != "posix":
        return _run_single_query(chain, question, technique, history)

    def _alarm_handler(signum: int, frame: Any) -> None:  # noqa: ARG001
        raise QueryTimeoutError(f"Query exceeded timeout of {timeout_seconds}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, float(timeout_seconds))
    try:
        return _run_single_query(chain, question, technique, history)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_suite(doc_path: Path, questions: List[str], k: int = 4) -> Dict[str, Any]:
    started = time.time()
    probe = StageProbe(heartbeat_seconds=_env_int("TEST_STAGE_HEARTBEAT_SECONDS", 15, minimum=5))
    install_stage_debug_hooks(probe)
    probe.start_heartbeat()
    preflight: Dict[str, Any] = {
        "doc_exists": doc_path.exists(),
        "k_requested": k,
    }
    preflight.update(_provider_snapshot())

    if not doc_path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")

    print(f"[INFO] Loading document: {doc_path}")
    loader_started = time.time()
    try:
        probe.note("initializing DocumentLoader")
        loader = DocumentLoader()
        probe.note("calling DocumentLoader.load")
        chunks = loader.load(str(doc_path))
        preflight["doc_load_ms"] = int((time.time() - loader_started) * 1000)
        preflight["chunks_count"] = len(chunks)
        print(f"[INFO] Total chunks: {len(chunks)}")
        probe.note(f"DocumentLoader.load returned {len(chunks)} chunks")
    except Exception as exc:  # noqa: BLE001
        preflight["doc_load_error"] = str(exc)
        preflight["doc_load_error_type"] = _classify_error(str(exc))
        preflight["doc_load_trace"] = traceback.format_exc(limit=3)
        probe.print_summary("STAGE SUMMARY BEFORE DOC LOAD FAILURE")
        probe.stop_heartbeat()
        raise

    print("[INFO] Building vector store")
    vector_started = time.time()
    try:
        probe.note("initializing VectorStore")
        vector_store = VectorStore()
        probe.note("calling VectorStore.build")
        vector_store.build(chunks)
        preflight["vector_build_ms"] = int((time.time() - vector_started) * 1000)
        probe.note("VectorStore.build returned successfully")
    except Exception as exc:  # noqa: BLE001
        preflight["vector_build_error"] = str(exc)
        preflight["vector_build_error_type"] = _classify_error(str(exc))
        preflight["vector_build_trace"] = traceback.format_exc(limit=3)
        probe.print_summary("STAGE SUMMARY BEFORE VECTOR BUILD FAILURE")
        probe.stop_heartbeat()
        raise

    probe.print_summary("STAGE SUMMARY AFTER LOAD + VECTOR BUILD")
    probe.stop_heartbeat()

    print("[INFO] Initializing RAG chain")
    chain_init_started = time.time()
    try:
        chain = RAGChain(vector_store)
        preflight["chain_init_ms"] = int((time.time() - chain_init_started) * 1000)
    except Exception as exc:  # noqa: BLE001
        preflight["chain_init_error"] = str(exc)
        preflight["chain_init_error_type"] = _classify_error(str(exc))
        preflight["chain_init_trace"] = traceback.format_exc(limit=3)
        raise

    # Preflight ping catches provider connectivity/auth issues once, before 53 cases fail.
    preflight_ping_started = time.time()
    try:
        _ = chain.query("Return only OK", conversation_history=[], technique="zero_shot")
        preflight["llm_ping_ok"] = True
        preflight["llm_ping_ms"] = int((time.time() - preflight_ping_started) * 1000)
    except Exception as exc:  # noqa: BLE001
        preflight["llm_ping_ok"] = False
        preflight["llm_ping_ms"] = int((time.time() - preflight_ping_started) * 1000)
        preflight["llm_ping_error"] = str(exc)
        preflight["llm_ping_error_type"] = _classify_error(str(exc))
        preflight["llm_ping_trace"] = traceback.format_exc(limit=3)
        print(f"[WARN] LLM preflight ping failed: {exc}")

    cases = _build_test_cases(questions)
    expanded_total = sum(len(TECHNIQUES) if tc.compare_all else 1 for tc in cases)

    provider = preflight.get("llm_provider", "ollama")
    query_timeout_seconds = _env_int("TEST_QUERY_TIMEOUT_SECONDS", 240, minimum=30)
    min_request_interval_seconds = _env_int(
        "TEST_MIN_REQUEST_INTERVAL_SECONDS",
        2 if provider == "groq" else 0,
        minimum=0,
    )
    max_consecutive_rate_limit_errors = _env_int(
        "TEST_MAX_CONSECUTIVE_RATE_LIMIT_ERRORS",
        8,
        minimum=1,
    )

    preflight["query_timeout_seconds"] = query_timeout_seconds
    preflight["min_request_interval_seconds"] = min_request_interval_seconds
    preflight["max_consecutive_rate_limit_errors"] = max_consecutive_rate_limit_errors

    print(
        f"[INFO] Executing {len(cases)} logical cases / {expanded_total} total query runs "
        f"(timeout={query_timeout_seconds}s, min_interval={min_request_interval_seconds}s)"
    )

    detailed_results: List[CaseResult] = []
    suite_aborted_early = False
    suite_abort_reason = ""
    execution_index = 0
    last_request_finished_at = 0.0
    consecutive_rate_limit_errors = 0

    for tc in cases:
        if suite_aborted_early:
            break
        techniques = TECHNIQUES if tc.compare_all else [tc.technique or "zero_shot"]

        for selected_technique in techniques:
            if suite_aborted_early:
                break
            execution_index += 1
            print(
                f"[CASE {execution_index}/{expanded_total}] {tc.case_id} | {selected_technique} | "
                f"question='{tc.question[:72]}'"
            )

            stage = "query_execute"
            attempt = 0
            last_exc: Exception | None = None
            result = None

            while attempt <= MAX_QUERY_RETRIES:
                if min_request_interval_seconds > 0 and last_request_finished_at > 0:
                    elapsed = time.time() - last_request_finished_at
                    wait_for = max(0.0, min_request_interval_seconds - elapsed)
                    if wait_for > 0:
                        print(f"[INFO] Pacing requests for provider threshold: sleeping {wait_for:.1f}s")
                        time.sleep(wait_for)

                print(
                    f"[INFO] Running attempt {attempt + 1}/{MAX_QUERY_RETRIES + 1} "
                    f"for {tc.case_id} ({selected_technique})"
                )
                attempt_started = time.time()
                try:
                    result = _run_single_query_with_timeout(
                        chain=chain,
                        question=tc.question,
                        technique=selected_technique,
                        history=tc.history if tc.with_history else [],
                        timeout_seconds=query_timeout_seconds,
                    )
                    elapsed_ms = int((time.time() - attempt_started) * 1000)
                    last_request_finished_at = time.time()
                    print(f"[OK] {tc.case_id} ({selected_technique}) completed in {elapsed_ms} ms")
                    break
                except Exception as exc:  # noqa: BLE001
                    last_request_finished_at = time.time()
                    last_exc = exc
                    err_text = str(exc)
                    elapsed_ms = int((time.time() - attempt_started) * 1000)

                    if isinstance(exc, QueryTimeoutError) and attempt < MAX_QUERY_RETRIES:
                        wait_seconds = TIMEOUT_RETRY_BACKOFF_SECONDS[min(attempt, len(TIMEOUT_RETRY_BACKOFF_SECONDS) - 1)]
                        print(
                            f"[WARN] Timeout on case {tc.case_id} ({selected_technique}) after {elapsed_ms} ms. "
                            f"Retrying in {wait_seconds}s (attempt {attempt + 1}/{MAX_QUERY_RETRIES})."
                        )
                        time.sleep(wait_seconds)
                        attempt += 1
                        continue

                    if is_rate_limit_or_quota_error(err_text) and attempt < MAX_QUERY_RETRIES:
                        retry_after = extract_retry_after_seconds(err_text)
                        wait_seconds = retry_after if retry_after is not None else RETRY_BACKOFF_SECONDS[min(attempt, len(RETRY_BACKOFF_SECONDS) - 1)]
                        print(
                            f"[WARN] Quota/rate limit on case {tc.case_id} ({selected_technique}). "
                            f"Retrying in {wait_seconds}s (attempt {attempt + 1}/{MAX_QUERY_RETRIES}); "
                            f"last error after {elapsed_ms} ms."
                        )
                        time.sleep(max(1, wait_seconds) + 1)
                        attempt += 1
                        continue
                    print(
                        f"[ERROR] Case {tc.case_id} ({selected_technique}) failed after {elapsed_ms} ms: "
                        f"{user_friendly_error(exc, stage=stage)}"
                    )
                    break

            if result is not None:
                consecutive_rate_limit_errors = 0
                answer = str(result.get("answer", ""))
                source_docs = result.get("source_documents", []) or []
                metrics = result.get("metrics", {}) or {}

                checks = _validate_case(
                    question=tc.question,
                    answer=answer,
                    source_docs=source_docs,
                    all_chunks=chunks,
                    metrics=metrics,
                )

                detailed_results.append(
                    CaseResult(
                        case_id=tc.case_id,
                        description=tc.description,
                        compare_all=tc.compare_all,
                        technique=selected_technique,
                        question=tc.question,
                        status="ok",
                        error_type="",
                        error_stage="",
                        error="",
                        error_trace="",
                        answer=answer,
                        rag_confidence=float(result.get("rag_confidence", 0.0) or 0.0),
                        groundedness=float(metrics.get("groundedness", 0.0) or 0.0),
                        completeness=float(metrics.get("completeness", 0.0) or 0.0),
                        clarity=float(metrics.get("clarity", 0.0) or 0.0),
                        latency_ms=int(result.get("latency_ms", 0) or 0),
                        retrieved_count=len(source_docs),
                        retrieved_topic_present=checks["retrieved_topic_present"],
                        corpus_topic_present=checks["corpus_topic_present"],
                        answer_says_not_found=checks["answer_says_not_found"],
                        answer_mentions_topic=checks["answer_mentions_topic"],
                        contradiction_flag=checks["contradiction_flag"],
                        groundedness_suspicious_high=checks["groundedness_suspicious_high"],
                        groundedness_suspicious_low=checks["groundedness_suspicious_low"],
                    )
                )
                print(
                    f"[CASE DONE] {tc.case_id} ({selected_technique}) status=ok "
                    f"g={float(metrics.get('groundedness', 0.0) or 0.0):.3f} "
                    f"rag={float(result.get('rag_confidence', 0.0) or 0.0):.3f}"
                )
            else:
                err_text = str(last_exc) if last_exc else "Unknown query error"
                err_trace = ""
                if last_exc is not None:
                    err_trace = "".join(
                        traceback.format_exception(type(last_exc), last_exc, last_exc.__traceback__, limit=5)
                    )
                detailed_results.append(
                    CaseResult(
                        case_id=tc.case_id,
                        description=tc.description,
                        compare_all=tc.compare_all,
                        technique=selected_technique,
                        question=tc.question,
                        status="error",
                        error_type=_classify_error(err_text),
                        error_stage=stage,
                        error=user_friendly_error(last_exc, stage=stage) if last_exc else err_text,
                        error_trace=err_trace,
                        answer="",
                        rag_confidence=0.0,
                        groundedness=0.0,
                        completeness=0.0,
                        clarity=0.0,
                        latency_ms=0,
                        retrieved_count=0,
                        retrieved_topic_present=False,
                        corpus_topic_present=False,
                        answer_says_not_found=False,
                        answer_mentions_topic=False,
                        contradiction_flag=False,
                        groundedness_suspicious_high=False,
                        groundedness_suspicious_low=False,
                    )
                )
                is_rate_limit = bool(last_exc and is_rate_limit_or_quota_error(str(last_exc)))
                if is_rate_limit:
                    consecutive_rate_limit_errors += 1
                    print(
                        f"[WARN] Consecutive quota/rate-limit terminal failures: "
                        f"{consecutive_rate_limit_errors}/{max_consecutive_rate_limit_errors}"
                    )
                    # Stop early if quota exhaustion is sustained; this avoids hours of opaque waiting.
                    if consecutive_rate_limit_errors >= max_consecutive_rate_limit_errors:
                        suite_aborted_early = True
                        suite_abort_reason = (
                            "Aborted after repeated quota/rate-limit failures. "
                            "Increase quota, reduce case count, or wait for quota reset."
                        )
                        print(f"[ABORT] {suite_abort_reason}")
                else:
                    consecutive_rate_limit_errors = 0

                print(f"[CASE DONE] {tc.case_id} ({selected_technique}) status=error")

    duration_s = round(time.time() - started, 2)

    # Aggregate diagnostics
    ok_rows = [r for r in detailed_results if r.status == "ok"]
    err_rows = [r for r in detailed_results if r.status == "error"]
    error_type_counts = dict(Counter(r.error_type for r in err_rows))
    error_stage_counts = dict(Counter(r.error_stage for r in err_rows))
    top_error_messages = dict(Counter(r.error for r in err_rows).most_common(10))

    by_technique: Dict[str, Dict[str, Any]] = {}
    for t in TECHNIQUES:
        rows = [r for r in ok_rows if r.technique == t]
        if not rows:
            by_technique[t] = {
                "count": 0,
                "avg_groundedness": 0.0,
                "avg_rag_confidence": 0.0,
                "avg_latency_ms": 0.0,
                "contradiction_flags": 0,
                "suspicious_high_groundedness": 0,
                "suspicious_low_groundedness": 0,
            }
            continue

        by_technique[t] = {
            "count": len(rows),
            "avg_groundedness": round(sum(r.groundedness for r in rows) / len(rows), 3),
            "avg_rag_confidence": round(sum(r.rag_confidence for r in rows) / len(rows), 3),
            "avg_latency_ms": round(sum(r.latency_ms for r in rows) / len(rows), 1),
            "contradiction_flags": sum(1 for r in rows if r.contradiction_flag),
            "suspicious_high_groundedness": sum(1 for r in rows if r.groundedness_suspicious_high),
            "suspicious_low_groundedness": sum(1 for r in rows if r.groundedness_suspicious_low),
        }

    summary = {
        "document": str(doc_path),
        "preflight": preflight,
        "total_cases_expected": expanded_total,
        "total_cases_executed": len(detailed_results),
        "ok_cases": len(ok_rows),
        "error_cases": len(err_rows),
        "duration_seconds": duration_s,
        "suite_aborted_early": suite_aborted_early,
        "suite_abort_reason": suite_abort_reason,
        "errors": {
            "by_type": error_type_counts,
            "by_stage": error_stage_counts,
            "top_messages": top_error_messages,
        },
        "flags": {
            "contradiction_flags": sum(1 for r in ok_rows if r.contradiction_flag),
            "suspicious_high_groundedness": sum(1 for r in ok_rows if r.groundedness_suspicious_high),
            "suspicious_low_groundedness": sum(1 for r in ok_rows if r.groundedness_suspicious_low),
        },
        "by_technique": by_technique,
    }

    return {
        "summary": summary,
        "results": [asdict(r) for r in detailed_results],
    }


def main() -> None:
    # Keep runtime provider/API behavior aligned with Streamlit app.
    load_dotenv()

    parser = argparse.ArgumentParser(description="Bypass-Streamlit end-to-end RAG test harness")
    parser.add_argument(
        "--doc",
        type=str,
        default="HR-Policy-Manual-2023.pdf",
        help="Path to the source knowledge document",
    )
    parser.add_argument(
        "--questions-file",
        type=str,
        default="",
        help="Optional text file with one question per line",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Top-k retrieval count (currently informational; chain uses internal k=4)",
    )
    args = parser.parse_args()

    doc_path = Path(args.doc)
    if not doc_path.is_absolute():
        doc_path = (Path.cwd() / doc_path).resolve()

    if args.questions_file:
        q_path = Path(args.questions_file)
        if not q_path.is_absolute():
            q_path = (Path.cwd() / q_path).resolve()
        questions = _load_questions_from_file(q_path)
    else:
        questions = _default_questions()

    output = run_suite(doc_path=doc_path, questions=questions, k=args.k)

    logs_dir = Path.cwd() / "logs"
    detailed_json = logs_dir / "test_results_detailed.json"
    summary_csv = logs_dir / "test_results_summary.csv"
    by_technique_csv = logs_dir / "test_results_by_technique.csv"
    validation_csv = logs_dir / "test_results_validation.csv"
    errors_csv = logs_dir / "test_results_errors.csv"

    _write_json(detailed_json, output)

    summary_rows = [
        {
            "document": output["summary"].get("document", ""),
            "total_cases_expected": output["summary"].get("total_cases_expected", 0),
            "total_cases_executed": output["summary"].get("total_cases_executed", 0),
            "ok_cases": output["summary"].get("ok_cases", 0),
            "error_cases": output["summary"].get("error_cases", 0),
            "duration_seconds": output["summary"].get("duration_seconds", 0),
            "suite_aborted_early": output["summary"].get("suite_aborted_early", False),
            "suite_abort_reason": output["summary"].get("suite_abort_reason", ""),
            "contradiction_flags": output["summary"].get("flags", {}).get("contradiction_flags", 0),
            "suspicious_high_groundedness": output["summary"].get("flags", {}).get("suspicious_high_groundedness", 0),
            "suspicious_low_groundedness": output["summary"].get("flags", {}).get("suspicious_low_groundedness", 0),
        }
    ]
    _write_csv(summary_csv, summary_rows)

    technique_rows = []
    for tech, stats in output["summary"]["by_technique"].items():
        row = {"technique": tech}
        row.update(stats)
        technique_rows.append(row)
    _write_csv(by_technique_csv, technique_rows)

    validation_rows = []
    for row in output["results"]:
        validation_rows.append({
            "case_id": row["case_id"],
            "technique": row["technique"],
            "question": row["question"],
            "status": row["status"],
            "error_type": row["error_type"],
            "error_stage": row["error_stage"],
            "rag_confidence": row["rag_confidence"],
            "groundedness": row["groundedness"],
            "completeness": row["completeness"],
            "clarity": row["clarity"],
            "latency_ms": row["latency_ms"],
            "answer_says_not_found": row["answer_says_not_found"],
            "retrieved_topic_present": row["retrieved_topic_present"],
            "corpus_topic_present": row["corpus_topic_present"],
            "contradiction_flag": row["contradiction_flag"],
            "groundedness_suspicious_high": row["groundedness_suspicious_high"],
            "groundedness_suspicious_low": row["groundedness_suspicious_low"],
        })
    _write_csv(validation_csv, validation_rows)

    error_rows = []
    for row in output["results"]:
        if row["status"] != "error":
            continue
        error_rows.append({
            "case_id": row["case_id"],
            "technique": row["technique"],
            "question": row["question"],
            "error_type": row["error_type"],
            "error_stage": row["error_stage"],
            "error": row["error"],
        })
    _write_csv(errors_csv, error_rows)

    print("\n===== TEST SUITE COMPLETE =====")
    print(json.dumps(output["summary"], indent=2))
    print(f"Detailed JSON: {detailed_json}")
    print(f"Summary CSV:   {summary_csv}")
    print(f"By-tech CSV:   {by_technique_csv}")
    print(f"Validation CSV:{validation_csv}")
    print(f"Errors CSV:    {errors_csv}")


if __name__ == "__main__":
    main()
