# Day 17 - Memory Systems for Agent - Benchmark Report

## 1. Objective

This lab compares two agents:

- **Baseline Agent**: keeps only short-term memory inside the current thread.
- **Advanced Agent**: uses short-term memory, persistent memory through `User.md`, and compact memory for long conversations.

The goal is not to make the agent store everything. The goal is to show how persistent memory improves cross-session recall, and how compaction helps reduce prompt load when conversations become long.

---

## 2. Test Result

All tests passed:

```text
4 passed
```

This means the main memory behaviors are working:

- `User.md` can be created, read, and edited.
- Advanced Agent can recall user facts across sessions.
- Compact memory can be triggered on long conversations.
- Prompt load is reduced when compact memory is active.

---

## 3. Standard Benchmark Result

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1611 | 16715 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 1811 | 24343 | 0.96 | 0.97 | 328 | 0 |

### Interpretation

In the standard benchmark, the Baseline Agent has cross-session recall equal to `0.00` because it only remembers information inside the current thread. When a new thread starts, it has no persistent memory and cannot recall previous user facts.

The Advanced Agent reaches cross-session recall of `0.96` and response quality of `0.97` because it stores durable user facts in `User.md` and loads them when answering recall questions in later sessions.

The Advanced Agent has higher prompt tokens processed than the Baseline Agent in this benchmark. This is expected because it loads persistent memory into the prompt. This is a trade-off: the agent spends more prompt tokens in normal conversations, but gains the ability to remember user facts across sessions.

Compactions are `0` in the standard benchmark because the conversations are not long enough to trigger memory compaction.

---

## 4. Long-Context Stress Benchmark Result

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 450 | 23699 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 512 | 19086 | 0.67 | 0.80 | 261 | 11 |

### Interpretation

In the long-context stress benchmark, the Advanced Agent triggers compaction `11` times. This shows that compact memory is working.

The Baseline Agent processes `23699` prompt tokens because it keeps carrying the full conversation history. The Advanced Agent processes only `19086` prompt tokens because older messages are compressed into a summary while only recent messages are kept directly in context.

This result supports the main idea of compact memory: it reduces prompt load in long conversations while still preserving enough useful context for the agent to answer.

The Advanced Agent also achieves better cross-session recall and response quality than the Baseline Agent in the stress benchmark, although the score is lower than in the standard benchmark because the long-context scenario is harder.

---

## 5. Trade-off Analysis

The Advanced Agent performs better than the Baseline Agent in memory recall and long-context handling, but it is also more complex.

### Advantages of Advanced Agent

- Remembers user facts across sessions through `User.md`.
- Supports cross-session recall.
- Reduces prompt load in long conversations through compaction.
- Creates a more realistic production-agent memory architecture.

### Limitations and Risks

- If fact extraction is wrong, incorrect information may be saved into memory.
- `User.md` can grow over time and may require cleanup or TTL-like policies.
- When users update their information, the system must overwrite outdated facts correctly.
- Persistent memory introduces privacy and security concerns.
- Memory write-back should be controlled carefully to avoid memory poisoning.

---

## 6. Conclusion

The Baseline Agent is useful as a simple comparison point, but it is not suitable for production use cases that require memory across sessions.

The Advanced Agent is closer to a production memory system because it combines persistent memory and compact memory. It improves cross-session recall and reduces prompt token usage in long conversations. However, it also requires better memory governance, such as clear rules for what to save, when to save, how to update facts, and how to delete user memory when requested.

Overall, the benchmark confirms the key lesson of Day 17: a useful agent needs more than a context window. It needs a carefully designed memory system.
