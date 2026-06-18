import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

LOG_DIR = Path("logs")
JSONL_PATH = LOG_DIR / "trace.jsonl"
CSV_PATH = LOG_DIR / "trace.csv"

CSV_COLUMNS = [
    "timestamp",
    "question",
    "technique",
    "answer",
    "rag_confidence",
    "used_web",
    "web_url",
    "latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "groundedness",
    "completeness",
    "clarity",
]


class TraceLogger:
    def __init__(self):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._ensure_csv_header()

    def _ensure_csv_header(self):
        if not CSV_PATH.exists():
            with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_COLUMNS)
            return

        with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, [])

        if existing_header == CSV_COLUMNS:
            return

        self._migrate_csv_schema(existing_header)

    def _migrate_csv_schema(self, existing_header):
        rows = []
        if existing_header:
            with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(dict(row))

        backup_path = CSV_PATH.with_suffix(".csv.bak")
        CSV_PATH.replace(backup_path)

        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})

    def log(self, payload: Dict[str, Any]):
        payload = self._to_json_safe(dict(payload))
        payload.setdefault("timestamp", datetime.utcnow().isoformat())

        with JSONL_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")

        with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                payload.get("timestamp", ""),
                payload.get("question", ""),
                payload.get("technique", ""),
                payload.get("answer", ""),
                payload.get("rag_confidence", ""),
                payload.get("used_web", ""),
                payload.get("web_url", ""),
                payload.get("latency_ms", ""),
                payload.get("prompt_tokens", ""),
                payload.get("completion_tokens", ""),
                payload.get("total_tokens", ""),
                payload.get("groundedness", ""),
                payload.get("completeness", ""),
                payload.get("clarity", ""),
            ])

    def _to_json_safe(self, value: Any) -> Any:
        """Recursively convert values to JSON-serializable native Python types."""
        if isinstance(value, dict):
            return {str(k): self._to_json_safe(v) for k, v in value.items()}

        if isinstance(value, (list, tuple, set)):
            return [self._to_json_safe(v) for v in value]

        # Handles numpy scalar types (e.g., float32/int64) without importing numpy.
        if hasattr(value, "item") and callable(getattr(value, "item")):
            try:
                return self._to_json_safe(value.item())
            except Exception:  # noqa: BLE001
                pass

        if isinstance(value, datetime):
            return value.isoformat()

        if isinstance(value, (str, int, float, bool)) or value is None:
            return value

        return str(value)
