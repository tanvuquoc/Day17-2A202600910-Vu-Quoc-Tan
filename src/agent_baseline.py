from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """
    Agent A:
    - remembers only inside one thread
    - has no User.md
    - forgets across new thread ids
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def _session(self, thread_id: str) -> SessionState:
        if thread_id not in self.sessions:
            self.sessions[thread_id] = SessionState()
        return self.sessions[thread_id]

    def _facts_from_thread(self, session: SessionState) -> dict[str, str]:
        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))
        return facts

    def _answer_from_facts(self, facts: dict[str, str], message: str) -> str:
        lower = message.lower()
        parts: list[str] = []

        if "tên" in lower and facts.get("name"):
            parts.append(f"tên là {facts['name']}")

        if ("đồ uống" in lower or "uống" in lower) and facts.get("favorite_drink"):
            parts.append(f"đồ uống yêu thích là {facts['favorite_drink']}")

        if ("món ăn" in lower or "ăn yêu thích" in lower) and facts.get("favorite_food"):
            parts.append(f"món ăn yêu thích là {facts['favorite_food']}")

        if ("nuôi" in lower or "con gì" in lower or "corgi" in lower) and facts.get("pet"):
            parts.append(f"bạn nuôi {facts['pet']}")

        if ("nghề" in lower or "làm gì" in lower) and facts.get("profession"):
            parts.append(f"nghề nghiệp là {facts['profession']}")

        if ("ở đâu" in lower or "nơi ở" in lower or "đang ở" in lower) and facts.get("location"):
            parts.append(f"hiện ở {facts['location']}")

        if ("style" in lower or "kiểu trả lời" in lower or "trả lời" in lower) and facts.get("response_style"):
            parts.append(f"style trả lời thích là {facts['response_style']}")

        if ("quan tâm" in lower or "mối quan tâm" in lower or "tóm tắt" in lower) and facts.get("interests"):
            parts.append(f"mối quan tâm chính là {facts['interests']}")

        if parts:
            return "Trong thread này mình nhớ: " + "; ".join(parts) + "."

        if any(k in lower for k in ["tên", "đồ uống", "nghề", "ở đâu", "style", "món ăn", "nuôi"]):
            return "Mình không có đủ thông tin trong thread hiện tại để nhớ chính xác."

        return "Mình đã ghi nhận trong phạm vi thread hiện tại."

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(thread_id)

        session.messages.append({"role": "user", "content": message})

        prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in session.messages)
        prompt_tokens = estimate_tokens(prompt_text)

        facts = self._facts_from_thread(session)
        answer = self._answer_from_facts(facts, message)

        answer_tokens = estimate_tokens(answer)

        session.messages.append({"role": "assistant", "content": answer})
        session.token_usage += answer_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "agent": "baseline",
            "thread_id": thread_id,
            "answer": answer,
            "tokens": answer_tokens,
            "prompt_tokens": prompt_tokens,
        }

    def _maybe_build_langchain_agent(self):
        return None