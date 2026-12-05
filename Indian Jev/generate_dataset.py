"""Step 2: Synthetic English + Hinglish RAG-gating dataset generator using Groq / OpenRouter."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

from schema import (
    KBMetadata,
    Message,
    QueryType,
    RAGGateDecision,
    RAGGateInput,
    format_state_prompt,
)

# Free-tier friendly default models per provider
DEFAULT_TEACHERS: Dict[str, Tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "google/gemma-4-26b-a4b-it:free"),
}

SCENARIO_SEEDS: List[Dict[str, Any]] = [
    {
        "kb": KBMetadata(
            kb_name="FinPay India Support",
            description="UPI limits, KYC rules, merchant settlement timelines, and refund policies.",
            domains=["fintech", "upi", "kyc"],
            has_docs=True,
        ),
        "style": "Hinglish (Roman Hindi + English)",
    },
    {
        "kb": KBMetadata(
            kb_name="Acme India HR Handbook",
            description="Leave policy, PF/gratuity rules, WFH guidelines, and health insurance claims.",
            domains=["hr", "policy", "benefits"],
            has_docs=True,
        ),
        "style": "English with Indian workplace context",
    },
    {
        "kb": KBMetadata(
            kb_name="BazaarKart E-Commerce Docs",
            description="Return windows, COD rules, warranty claims, and shipping SLA.",
            domains=["ecommerce", "orders", "returns"],
            has_docs=True,
        ),
        "style": "Mixed English and Roman Hindi (Hinglish)",
    },
    {
        "kb": KBMetadata(
            kb_name="Empty Workspace KB",
            description="No documents uploaded yet.",
            domains=[],
            has_docs=False,
        ),
        "style": "Hinglish (Roman Hindi + English)",
    },
    {
        "kb": KBMetadata(
            kb_name="CA TaxAssist India",
            description="Internal client circulars on GST filing, Section 44ADA, and TDS deadlines.",
            domains=["tax", "gst", "compliance"],
            has_docs=True,
        ),
        "style": "English + Hinglish mix",
    },
    {
        "kb": KBMetadata(
            kb_name="DevRepo Codebase & Architecture",
            description="Python/TypeScript source files, model architectures, config schemas, training scripts, and API routes.",
            domains=["codebase", "python", "architecture", "ml"],
            has_docs=True,
        ),
        "style": "Mixed English and Roman Hindi (Hinglish) developer chat",
    },
    {
        "kb": KBMetadata(
            kb_name="CloudPulse SaaS API Docs",
            description="API keys, webhook signatures, rate limits, SDK error codes, and billing tiers.",
            domains=["saas", "api", "webhooks"],
            has_docs=True,
        ),
        "style": "English + Hinglish mix",
    },
    {
        "kb": KBMetadata(
            kb_name="ArogyaCare Clinic & Lab Docs",
            description="Lab test fasting rules, report timelines, doctor slot timings, and cashless insurance panels.",
            domains=["healthcare", "diagnostics", "insurance"],
            has_docs=True,
        ),
        "style": "Hinglish (Roman Hindi + English)",
    },
    {
        "kb": KBMetadata(
            kb_name="LearnBharat EdTech Portal",
            description="Course syllabus, batch schedules, scholarship eligibility, and fee refund rules.",
            domains=["education", "courses", "admissions"],
            has_docs=True,
        ),
        "style": "Hinglish (Roman Hindi + English)",
    },
    {
        "kb": KBMetadata(
            kb_name="LegalDesk India Contracts",
            description="Standard NDA clauses, vendor SLA penalties, notice periods, and compliance checklists.",
            domains=["legal", "contracts", "compliance"],
            has_docs=True,
        ),
        "style": "English with Indian legal/business context",
    },
]

TARGET_BUCKETS: List[str] = [
    "Clear private_docs_rag (needs_rag prob ~0.85-0.98)",
    "Clear general_knowledge (needs_rag prob ~0.02-0.15, answerable without private KB)",
    "Greeting or chitchat (needs_rag prob ~0.01-0.05)",
    "Ambiguous follow-up needing clarification (clarification_needed, needs_rag prob ~0.35-0.65)",
    "Borderline / uncertain case where KB might or might not help (needs_rag prob ~0.45-0.75)",
]


class TeacherSample(BaseModel):
    """Combined input + soft-labeled output expected from the Teacher LLM."""

    history_summary: Optional[str] = None
    recent_messages: List[Message] = Field(default_factory=list)
    current_query: str
    decision: RAGGateDecision


def build_clients(providers: List[str]) -> List[Tuple[str, OpenAI, str]]:
    """Initialize OpenAI-compatible clients for requested providers."""
    clients: List[Tuple[str, OpenAI, str]] = []
    for name in providers:
        env_var = f"{name.upper()}_API_KEY"
        api_key = os.getenv(env_var)
        if not api_key:
            continue
        base_url, model = DEFAULT_TEACHERS[name]
        clients.append((name, OpenAI(api_key=api_key, base_url=base_url), model))
    if not clients:
        raise RuntimeError(
            "No API keys found. Set GROQ_API_KEY and/or OPENROUTER_API_KEY in your environment."
        )
    return clients


def verify_clients(clients: List[Tuple[str, OpenAI, str]]) -> None:
    """Fail fast if any configured provider/model cannot be reached."""
    for name, client, model in clients:
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=5,
            )
            print(f"[ok] Provider '{name}' ({model}) reachable.")
        except Exception as err:
            print(f"[error] Provider '{name}' ({model}) failed preflight check: {err}")
            sys.exit(1)


def build_teacher_prompt(kb: KBMetadata, style: str, bucket: str) -> str:
    """Create the prompt asking the Teacher LLM for a realistic sample + soft probabilities."""
    return f"""Generate ONE realistic multi-turn chat scenario and calibrated RAG-gating decision in JSON.

Scenario constraints:
- Language style: {style}
- Target category: {bucket}
- Knowledge Base Metadata: {kb.model_dump_json()}

Rules:
1. Create 1 to 6 realistic `recent_messages` (user/assistant) and optionally a short `history_summary` of older turns.
2. `current_query` must feel natural for Indian users (e.g., Roman Hindi/Hinglish like "bhai mera refund kab aayega?" or Indian English).
3. Assign HONEST, CALIBRATED probabilities (avoid always outputting 0.99 or 0.01; reflect genuine ambiguity).
4. `decision.query_type.probs` keys MUST be exact:
   "greeting_chitchat", "general_knowledge", "private_docs_rag", "clarification_needed"
   and their probabilities must sum to ~1.0.
5. `decision.needs_rag.value` must be true iff `decision.needs_rag.prob >= 0.5`.
6. If `kb.has_docs` is false, `needs_rag.prob` should normally be low (<0.2) unless the user explicitly expects a doc lookup.

Return ONLY valid JSON matching this exact structure:
{{
  "history_summary": null or "short string",
  "recent_messages": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}],
  "current_query": "...",
  "decision": {{
    "needs_rag": {{"value": true, "prob": 0.88}},
    "query_type": {{
      "value": "private_docs_rag",
      "probs": {{
        "greeting_chitchat": 0.02,
        "general_knowledge": 0.08,
        "private_docs_rag": 0.86,
        "clarification_needed": 0.04
      }}
    }},
    "confidence_score": 0.86
  }}
}}"""


def normalize_probs(decision: RAGGateDecision) -> RAGGateDecision:
    """Ensure all 4 QueryType keys exist and sum to 1.0."""
    raw = {qt: max(0.0, float(decision.query_type.probs.get(qt, 0.0))) for qt in QueryType}
    total = sum(raw.values())
    if total <= 0.0:
        raw = {qt: 0.25 for qt in QueryType}
        total = 1.0
    decision.query_type.probs = {qt: round(val / total, 4) for qt, val in raw.items()}
    return decision


def request_sample(
    client: OpenAI,
    model: str,
    kb: KBMetadata,
    style: str,
    bucket: str,
    max_retries: int = 3,
) -> Optional[Dict[str, Any]]:
    """Call Teacher LLM with exponential backoff and validate via schema.py."""
    prompt = build_teacher_prompt(kb, style, bucket)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You output strict JSON only. No markdown."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.85,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or "{}"
            parsed = TeacherSample.model_validate_json(content)
            decision = normalize_probs(parsed.decision)
            gate_input = RAGGateInput(
                kb_metadata=kb,
                history_summary=parsed.history_summary,
                recent_messages=parsed.recent_messages,
                current_query=parsed.current_query,
            )
            return {
                "prompt": format_state_prompt(gate_input),
                "input": gate_input.model_dump(mode="json"),
                "label": decision.model_dump(mode="json"),
                "teacher_model": model,
            }
        except (ValidationError, json.JSONDecodeError):
            return None
        except Exception as err:
            wait = 2 ** (attempt + 1)
            print(f"[warn] API error ({err}); retrying in {wait}s...")
            time.sleep(wait)
    return None


def write_splits(records: List[Dict[str, Any]], out_dir: Path, seed: int = 42) -> None:
    """Stratified 80/10/10 split by query_type into train, cal_val, and test JSONL files."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        qtype = rec["label"]["query_type"]["value"]
        buckets.setdefault(qtype, []).append(rec)

    train_rows, val_rows, test_rows = [], [], []
    for rows in buckets.values():
        rng.shuffle(rows)
        n = len(rows)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        train_rows.extend(rows[:n_train])
        val_rows.extend(rows[n_train : n_train + n_val])
        test_rows.extend(rows[n_train + n_val :])

    for rows in (train_rows, val_rows, test_rows):
        rng.shuffle(rows)

    splits = {
        "train.jsonl": train_rows,
        "cal_val.jsonl": val_rows,
        "test.jsonl": test_rows,
    }
    for filename, rows in splits.items():
        path = out_dir / filename
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian Jev dataset.")
    parser.add_argument("--num-samples", type=int, default=150)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["groq", "openrouter"],
        choices=list(DEFAULT_TEACHERS.keys()),
    )
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "raw_samples.jsonl"
    clients = build_clients(args.providers)
    verify_clients(clients)

    existing: List[Dict[str, Any]] = []
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(existing)} cached samples from {raw_path}")

    rng = random.Random(42)
    consecutive_failures = 0
    max_consecutive_failures = 10
    with raw_path.open("a", encoding="utf-8") as raw_file:
        idx = len(existing)
        while len(existing) < args.num_samples:
            provider_name, client, model = clients[idx % len(clients)]
            seed = rng.choice(SCENARIO_SEEDS)
            bucket = TARGET_BUCKETS[idx % len(TARGET_BUCKETS)]
            idx += 1

            record = request_sample(client, model, seed["kb"], seed["style"], bucket)
            if record:
                consecutive_failures = 0
                record["teacher_provider"] = provider_name
                existing.append(record)
                raw_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                raw_file.flush()
                print(f"[{len(existing)}/{args.num_samples}] {provider_name} -> {bucket.split('(')[0].strip()}")
            else:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    print(f"[error] {max_consecutive_failures} consecutive failures. Stopping.")
                    sys.exit(1)
            time.sleep(args.delay)

    write_splits(existing[: args.num_samples], args.out_dir)


if __name__ == "__main__":
    main()

