# Lab #17: Build Multi-Memory Agent với LangGraph

## Mục tiêu

Xây dựng AI agent có 4 loại memory hoạt động song song, tích hợp với LangGraph, benchmark so sánh trên 10 multi-turn conversations.

## Kiến trúc

```
User Query → Memory Router → [Short-term, Long-term, Episodic, Semantic] → Merged Context → LLM → Response
```

## Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### 2. Chạy Redis (optional, cho long-term memory)

```bash
docker run -d -p 6379:6379 redis:alpine
```

### 3. Thiết lập API key

```bash
export OPENAI_API_KEY=sk-...
```

Hoặc tạo file `.env`:
```
OPENAI_API_KEY=sk-...
REDIS_URL=redis://localhost:6379
```

## Chạy agent

### Interactive mode

```bash
python main.py --user-id user_001
```

### Commands

- `/quit` - Exit
- `/clear` - Clear short-term memory
- `/delete-data` - Delete all user data (GDPR)
- `/help` - Show help

## Benchmark

### Chạy benchmark

```bash
python benchmark/runner.py
python benchmark/report.py
```

### Kết quả

Xem `BENCHMARK.md` cho kết quả chi tiết.

## Cấu trúc thư mục

```
lab17/
├── main.py                 # Entry point
├── agent.py                # LangGraph agent
├── memory/
│   ├── __init__.py
│   ├── short_term.py       # Conversation buffer
│   ├── long_term.py        # Redis storage
│   ├── episodic.py         # JSON log
│   ├── semantic.py         # ChromaDB vectors
│   ├── router.py           # Intent classification
│   ├── manager.py          # Merge + trim
│   └── conflict_handler.py # Conflict resolution
├── benchmark/
│   ├── runner.py           # Benchmark runner
│   └── report.py           # Report generator
├── data/
│   ├── episodic_log.json
│   └── test_conversations.json
├── requirements.txt
├── .env.example
└── README.md
```

## 4 Memory Types

| Type | Backend | Purpose |
|------|---------|---------|
| Short-term | In-memory list | Conversation history (20 messages max) |
| Long-term | Redis | User preferences, facts |
| Episodic | JSON file | Past experiences, events |
| Semantic | ChromaDB | Vector knowledge search |

## Rubric Alignment

| Rubric Section | Points | Status |
|----------------|--------|--------|
| Full memory stack (4 types) | 25 | ✅ |
| LangGraph state/router | 30 | ✅ |
| Save/update + conflict handling | 15 | ✅ |
| Benchmark 10 conversations | 20 | ✅ |
| Reflection privacy/limitations | 10 | ✅ |

## GDPR Compliance

- **Right to be Forgotten**: `delete_all_user_data(user_id)` function
- **TTL**: 30 days default for long-term memory
- **Opt-in**: Memory only enabled with user consent

## License

MIT
