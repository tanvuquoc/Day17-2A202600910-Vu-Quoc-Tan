from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig
from memory_store import CompactMemoryManager, UserProfileStore
from model_provider import ProviderConfig


def make_config(tmp_path: Path) -> LabConfig:
    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    data_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    dummy_model = ProviderConfig(
        provider="openrouter",
        model_name="offline-dummy-model",
        temperature=0.0,
    )

    return LabConfig(
        base_dir=tmp_path,
        data_dir=data_dir,
        state_dir=state_dir,
        compact_threshold_tokens=60,
        compact_keep_messages=4,
        model=dummy_model,
        judge_model=dummy_model,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    assert store.file_size("u1") == 0

    path = store.write_text("u1", "# User Profile\n\n## Facts\n- name: DũngCT\n")
    assert path.exists()
    assert "DũngCT" in store.read_text("u1")

    changed = store.edit_text("u1", "DũngCT", "DũngCT Updated")
    assert changed is True
    assert "DũngCT Updated" in store.read_text("u1")
    assert store.file_size("u1") > 0


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=30, keep_messages=2)

    for i in range(10):
        manager.append(
            thread_id="thread-1",
            role="user",
            content=f"Đây là một message khá dài để ép compact chạy lần {i}. " * 3,
        )

    ctx = manager.context("thread-1")

    assert ctx["compactions"] > 0
    assert len(ctx["messages"]) <= 2
    assert ctx["summary"]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user_id = "dungct"

    baseline.reply(user_id, "thread-a", "Chào bạn, mình tên là DũngCT.")
    baseline_answer = baseline.reply(user_id, "thread-b", "Mình tên gì?")["answer"]

    advanced.reply(user_id, "thread-a", "Chào bạn, mình tên là DũngCT.")
    advanced_answer = advanced.reply(user_id, "thread-b", "Mình tên gì?")["answer"]

    assert "DũngCT" not in baseline_answer
    assert "DũngCT" in advanced_answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    user_id = "stress-user"

    long_turns = [
        f"Message {i}: " + ("nội dung dài để làm context phình to " * 12)
        for i in range(20)
    ]

    for turn in long_turns:
        baseline.reply(user_id, "long-thread", turn)
        advanced.reply(user_id, "long-thread", turn)

    assert advanced.compaction_count("long-thread") > 0
    assert advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")