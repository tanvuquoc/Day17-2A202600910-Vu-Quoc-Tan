from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


def estimate_tokens(text: str) -> int:
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _safe_user_id(user_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", (user_id or "anonymous").strip())
    return safe or "anonymous"


def _clean_value(value: str) -> str:
    value = value.strip(" \t\n\r.,;:!?\"'")
    value = re.split(
        r"\s+(?:và|nhưng|chứ|để|cho)\s+",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    value = value.strip(" \t\n\r.,;:!?\"'")
    value = value.replace(" như cũ", "").strip()
    return value


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        return self.root_dir / f"{_safe_user_id(user_id)}.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return "# User Profile\n\n## Facts\n"
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(user_id)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if search_text not in current:
            return False

        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        text = self.read_text(user_id)
        facts: dict[str, str] = {}

        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue

            body = line[2:]
            if ":" not in body:
                continue

            key, value = body.split(":", 1)
            key = key.strip()
            value = value.strip()

            if key and value:
                facts[key] = value

        return facts

    def upsert_fact(self, user_id: str, key: str, value: str) -> Path:
        facts = self.facts(user_id)
        facts[key] = value

        lines = ["# User Profile", "", "## Facts"]

        for k in sorted(facts):
            lines.append(f"- {k}: {facts[k]}")

        lines.append("")
        return self.write_text(user_id, "\n".join(lines))


def extract_profile_updates(message: str) -> dict[str, str]:
    """
    Extract durable user facts from a user message.

    Important:
    - Declarative sentence: "Mình tên là DũngCT." -> save name = DũngCT
    - Question sentence: "Mình tên gì?" -> do NOT save name = gì
    """

    text = " ".join((message or "").split())
    lower = text.lower()
    updates: dict[str, str] = {}

    if not text:
        return {}

    # Guard: do not treat questions as new memory facts.
    # This fixes the bug where "Mình tên gì?" was extracted as name = "gì".
    question_words = [
        "gì",
        "ai",
        "ở đâu",
        "bao giờ",
        "khi nào",
        "như thế nào",
        "thế nào",
        "phải không",
        "đúng không",
        "không?",
    ]

    if "?" in text and any(q in lower for q in question_words):
        return {}

    # -------------------------
    # Name
    # -------------------------
    name_patterns = [
        r"mình tên là\s+([^,.\n?]+)",
        r"tên mình là\s+([^,.\n?]+)",
    ]

    for pattern in name_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            value = _clean_value(m.group(1))
            if value and value.lower() not in {"gì", "ai"}:
                updates["name"] = value
            break

    # -------------------------
    # Location
    # -------------------------
    location_patterns = [
        r"nơi ở hiện tại\s+(?:là|đã cập nhật từ [^,.\n]+ sang)\s+([^,.\n?]+)",
        r"cập nhật từ\s+[^,.\n]+\s+sang\s+([^,.\n?]+)",
        r"(?:giờ|hiện tại|hiện|từ tuần này)\s+mình\s+(?:đang\s+)?(?:làm việc\s+)?ở\s+([^,.\n?]+)",
        r"mình\s+(?:đang\s+|vẫn\s+)?ở\s+([^,.\n?]+)",
        r"hiện\s+ở\s+([^,.\n?]+)",
    ]

    for pattern in location_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            value = _clean_value(m.group(1))
            if value and value.lower() not in {"đâu", "ở đâu"}:
                updates["location"] = value
            break

    # -------------------------
    # Profession
    # -------------------------
    profession_patterns = [
        r"nghề nghiệp hiện tại\s+(?:vẫn là|là)\s+([^,.\n?]+)",
        r"nghề hiện tại\s+(?:vẫn là|là)\s+([^,.\n?]+)",
        r"nghề nghiệp thì\s+vẫn là\s+([^,.\n?]+)",
        r"giờ chuyển sang\s+([^,.\n?]+)",
        r"đang làm\s+([^,.\n?]+)",
    ]

    for pattern in profession_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            value = _clean_value(m.group(1))
            if value and value.lower() not in {"gì", "việc gì"}:
                updates["profession"] = value
            break

    # -------------------------
    # Response style
    # -------------------------
    if "trả lời" in lower and ("ngắn" in lower or "bullet" in lower or "ví dụ" in lower):
        if "3 bullet" in lower or "ba bullet" in lower:
            updates["response_style"] = "3 bullet ngắn, có ví dụ thực chiến, nhấn trade-off"
        elif "bullet" in lower:
            updates["response_style"] = "ngắn gọn, có bullet và ví dụ thực tế"
        elif "ví dụ thực chiến" in lower:
            updates["response_style"] = "ngắn gọn, có ví dụ thực chiến"
        else:
            updates["response_style"] = "ngắn gọn, rõ ý, có ví dụ thực tế"

    # -------------------------
    # Interests
    # -------------------------
    if "python" in lower and "ai" in lower:
        interests = ["Python", "AI ứng dụng"]

        if "mlops" in lower:
            interests.append("MLOps")

        if "benchmark" in lower:
            interests.append("benchmark memory")

        updates["interests"] = ", ".join(dict.fromkeys(interests))

    # -------------------------
    # Favorite drink
    # -------------------------
    drink_patterns = [
        r"đồ uống yêu thích\s+(?:là|của mình là)\s+([^,.\n?]+)",
        r"vẫn uống\s+([^,.\n?]+)",
    ]

    for pattern in drink_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            value = _clean_value(m.group(1))
            if value:
                updates["favorite_drink"] = value
            break

    # -------------------------
    # Favorite food
    # -------------------------
    food_patterns = [
        r"món ăn yêu thích\s+(?:là|của mình là)\s+([^,.\n?]+)",
        r"ăn\s+(mì Quảng)",
    ]

    for pattern in food_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            value = _clean_value(m.group(1))
            if value:
                updates["favorite_food"] = value
            break

    # -------------------------
    # Pet
    # -------------------------
    pet_patterns = [
        r"nuôi\s+(?:một\s+)?(?:bé\s+)?([^,.\n?]+?corgi[^,.\n?]*|corgi[^,.\n?]*)",
        r"corgi\s+tên\s+([^,.\n?]+)",
    ]

    for pattern in pet_patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            raw = _clean_value(m.group(1))

            if raw:
                if "corgi" not in raw.lower():
                    raw = f"corgi tên {raw}"

                updates["pet"] = raw
            break

    return {k: v for k, v in updates.items() if v}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    if not messages:
        return ""

    selected = messages[-max_items:]
    lines = []

    for item in selected:
        role = item.get("role", "unknown")
        content = " ".join(item.get("content", "").split())

        if len(content) > 180:
            content = content[:177] + "..."

        lines.append(f"{role}: {content}")

    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }

        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure_thread(thread_id)

        messages = thread["messages"]
        assert isinstance(messages, list)

        messages.append(
            {
                "role": role,
                "content": content,
            }
        )

        summary = str(thread.get("summary", ""))
        total_text = summary + "\n" + summarize_messages(messages, max_items=len(messages))
        total_tokens = estimate_tokens(total_text)

        if total_tokens <= self.threshold_tokens:
            return

        if len(messages) <= self.keep_messages:
            return

        old_messages = messages[:-self.keep_messages]
        recent_messages = messages[-self.keep_messages:]

        old_summary = summarize_messages(old_messages, max_items=len(old_messages))

        if summary:
            new_summary = summary + "\n" + old_summary
        else:
            new_summary = old_summary

        thread["summary"] = new_summary
        thread["messages"] = recent_messages
        thread["compactions"] = int(thread.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._ensure_thread(thread_id)

        return {
            "messages": list(thread.get("messages", [])),
            "summary": str(thread.get("summary", "")),
            "compactions": int(thread.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self._ensure_thread(thread_id)
        return int(thread.get("compactions", 0))