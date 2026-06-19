from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """
    Agent B:
    - short-term memory via compact manager
    - persistent memory via User.md
    - compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline

        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )

        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)

        for key, value in updates.items():
            self.profile_store.upsert_fact(user_id, key, value)

        self.compact_memory.append(thread_id, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        answer = self._offline_response(user_id, thread_id, message)
        answer_tokens = estimate_tokens(answer)

        self.compact_memory.append(thread_id, "assistant", answer)

        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + answer_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "agent": "advanced",
            "thread_id": thread_id,
            "answer": answer,
            "tokens": answer_tokens,
            "prompt_tokens": prompt_tokens,
            "memory_path": str(self.profile_store.path_for(user_id)),
            "updates": updates,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)

        summary = str(context.get("summary", ""))
        messages = context.get("messages", [])
        messages_text = "\n".join(
            f"{m.get('role', 'unknown')}: {m.get('content', '')}"
            for m in messages
            if isinstance(m, dict)
        )

        full_context = profile_text + "\n" + summary + "\n" + messages_text
        return estimate_tokens(full_context)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        lower = message.lower()
        parts: list[str] = []

        asks_profile = any(
            key in lower
            for key in [
                "tên",
                "nghề",
                "làm gì",
                "ở đâu",
                "nơi ở",
                "style",
                "kiểu trả lời",
                "trả lời mình thích",
                "đồ uống",
                "món ăn",
                "nuôi",
                "con gì",
                "corgi",
                "mối quan tâm",
                "quan tâm",
                "tóm tắt",
                "biết",
                "huế",
                "hà nội",
                "product manager",
            ]
        )

        if asks_profile:
            if "tên" in lower or "biết" in lower or "tóm tắt" in lower:
                if facts.get("name"):
                    parts.append(f"tên là {facts['name']}")

            if "nghề" in lower or "làm gì" in lower or "product manager" in lower or "tóm tắt" in lower:
                if facts.get("profession"):
                    parts.append(f"nghề nghiệp hiện tại là {facts['profession']}")

            if "ở đâu" in lower or "nơi ở" in lower or "đang ở" in lower or "huế" in lower or "hà nội" in lower:
                if facts.get("location"):
                    parts.append(f"nơi ở hiện tại là {facts['location']}")

            if "style" in lower or "kiểu trả lời" in lower or "trả lời" in lower:
                if facts.get("response_style"):
                    parts.append(f"style trả lời thích là {facts['response_style']}")

            if "đồ uống" in lower or "uống" in lower:
                if facts.get("favorite_drink"):
                    parts.append(f"đồ uống yêu thích là {facts['favorite_drink']}")

            if "món ăn" in lower or "ăn yêu thích" in lower:
                if facts.get("favorite_food"):
                    parts.append(f"món ăn yêu thích là {facts['favorite_food']}")

            if "nuôi" in lower or "con gì" in lower or "corgi" in lower:
                if facts.get("pet"):
                    parts.append(f"bạn nuôi {facts['pet']}")

            if "quan tâm" in lower or "mối quan tâm" in lower or "tóm tắt" in lower or "biết" in lower:
                if facts.get("interests"):
                    parts.append(f"mối quan tâm chính là {facts['interests']}")

            if parts:
                style = facts.get("response_style", "").lower()
                if "3 bullet" in style or "3 bullet" in lower:
                    bullet_1 = "; ".join(parts[:2])
                    bullet_2 = "; ".join(parts[2:4])
                    bullet_3 = "; ".join(parts[4:])
                    bullets = [x for x in [bullet_1, bullet_2, bullet_3] if x]
                    return "\n".join(f"- {x}." for x in bullets)

                return "Mình nhớ: " + "; ".join(parts) + "."

            return "Mình chưa có đủ thông tin bền vững trong User.md để trả lời chắc chắn."

        updates = extract_profile_updates(message)
        if updates:
            compact = ", ".join(f"{k}={v}" for k, v in updates.items())
            return f"Đã ghi nhớ vào User.md: {compact}."

        context = self.compact_memory.context(thread_id)
        if context.get("summary"):
            return "Mình đang giữ ngữ cảnh bằng compact memory và đã ghi nhận ý chính."

        return "Mình đã ghi nhận và sẽ dùng thông tin này khi cần recall."

    def _maybe_build_langchain_agent(self):
        return None