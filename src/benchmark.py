from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")

    return data


def _contains(answer: str, expected: str) -> bool:
    return expected.lower() in answer.lower()


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 1.0

    hits = sum(1 for item in expected if _contains(answer, item))
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    if not answer.strip():
        return 0.0

    if not expected:
        return 0.7

    hits = sum(1 for item in expected if _contains(answer, item))
    ratio = hits / len(expected)

    score = 0.2 + 0.8 * ratio

    bad_phrases = [
        "không có đủ thông tin",
        "chưa có đủ thông tin",
        "không biết",
    ]
    if any(p in answer.lower() for p in bad_phrases):
        score -= 0.2

    return max(0.0, min(1.0, score))


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    used_threads: set[str] = set()
    used_users: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = conv["id"]
        user_id = conv["user_id"]
        used_users.add(user_id)

        main_thread = f"{conv_id}-main"
        used_threads.add(main_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id=user_id, thread_id=main_thread, message=turn)

        for idx, question_obj in enumerate(conv.get("recall_questions", []), start=1):
            recall_thread = f"{conv_id}-recall-{idx}"
            used_threads.add(recall_thread)

            result = agent.reply(
                user_id=user_id,
                thread_id=recall_thread,
                message=question_obj["question"],
            )

            answer = result["answer"]
            expected = question_obj.get("expected_contains", [])

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens = sum(agent.token_usage(thread_id) for thread_id in used_threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread_id) for thread_id in used_threads)

    if hasattr(agent, "memory_file_size"):
        memory_growth = sum(agent.memory_file_size(user_id) for user_id in used_users)
    else:
        memory_growth = 0

    compactions = sum(agent.compaction_count(thread_id) for thread_id in used_threads)

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]

    table = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]

    try:
        from tabulate import tabulate

        return tabulate(table, headers=headers, tablefmt="github")
    except ImportError:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in table:
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
        return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], config) -> None:
    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    rows = [
        run_agent_benchmark("Baseline", baseline, conversations, config),
        run_agent_benchmark("Advanced", advanced, conversations, config),
    ]

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(format_rows(rows))


def main() -> None:
    config = load_config(Path(__file__).resolve().parent.parent)

    standard_path = config.data_dir / "conversations.json"
    stress_path = config.data_dir / "advanced_long_context.json"

    standard_conversations = load_conversations(standard_path)
    stress_conversations = load_conversations(stress_path)

    _run_suite("STANDARD BENCHMARK", standard_conversations, config)
    _run_suite("LONG-CONTEXT STRESS BENCHMARK", stress_conversations, config)


if __name__ == "__main__":
    main()