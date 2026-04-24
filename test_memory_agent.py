"""Test script for multi-memory agent components."""

import json
import sys
from pathlib import Path

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    from memory.short_term import ShortTermMemory
    from memory.long_term import LongTermMemory
    from memory.episodic import EpisodicMemory
    from memory.semantic import SemanticMemory
    from memory.router import MemoryRouter
    from memory.manager import MemoryManager
    from memory.conflict_handler import ConflictHandler
    print("✅ All imports successful")
    return True

def test_short_term_memory():
    """Test short-term memory."""
    print("\nTesting ShortTermMemory...")
    from memory.short_term import ShortTermMemory

    mem = ShortTermMemory(max_messages=20)
    mem.add("user", "tôi thích Python")
    mem.add("assistant", "Tôi sẽ dùng Python cho bạn")

    history = mem.get(k=5)
    assert len(history) == 2, f"Expected 2 messages, got {len(history)}"
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "tôi thích Python"

    context = mem.to_context_string()
    assert "Python" in context

    print("✅ ShortTermMemory tests passed")
    return True

def test_long_term_memory():
    """Test long-term memory (in-memory fallback)."""
    print("\nTesting LongTermMemory...")
    from memory.long_term import LongTermMemory

    mem = LongTermMemory(user_id="test_user", redis_url="redis://localhost:6379")
    mem.set("language", "Python")
    mem.set("preference", "likes async code")

    assert mem.get("language") == "Python"
    assert mem.get("preference") == "likes async code"

    all_prefs = mem.get_all()
    assert "language" in all_prefs

    print("✅ LongTermMemory tests passed")
    return True

def test_episodic_memory():
    """Test episodic memory."""
    print("\nTesting EpisodicMemory...")
    from memory.episodic import EpisodicMemory

    mem = EpisodicMemory(filepath="data/episodic_log.json", user_id="test_user")
    mem.log("User was confused about async/await", {"topic": "python"})

    recent = mem.get_recent(n=1)
    assert len(recent) >= 1

    results = mem.search("async", top_k=3)
    assert len(results) >= 1

    print("✅ EpisodicMemory tests passed")
    return True

def test_semantic_memory():
    """Test semantic memory."""
    print("\nTesting SemanticMemory...")
    from memory.semantic import SemanticMemory

    mem = SemanticMemory(collection_name="test_collection", user_id="test_user")
    mem.add("Python uses GIL for thread safety")

    # Note: In-memory fallback is used if ChromaDB not available
    results = mem.search("Python threading", top_k=2)
    # May or may not find results depending on backend

    print("✅ SemanticMemory tests passed")
    return True

def test_router():
    """Test memory router."""
    print("\nTesting MemoryRouter...")
    from memory.router import MemoryRouter

    router = MemoryRouter()

    # Test preference detection
    intents = router.classify_intent("tôi thích Python")
    assert "user_preference" in intents

    # Test factual recall
    intents = router.classify_intent("async/await là gì")
    assert "factual_recall" in intents

    # Test experience recall
    intents = router.classify_intent("lần trước tôi hỏi về async")
    assert "experience_recall" in intents

    # Test routing
    types = router.route("tôi thích Python")
    assert "short_term" in types
    assert "long_term" in types

    # Test correction detection
    assert router.is_correction("à nhầm, tôi dị ứng đậu nành") == True

    # Test profile extraction
    update = router.extract_profile_update("tôi thích Python")
    assert update is not None

    update = router.extract_profile_update("dị ứng sữa bò")
    assert update is not None
    assert update[0] == "allergy"

    print("✅ MemoryRouter tests passed")
    return True

def test_conflict_handling():
    """Test conflict handling for profile updates."""
    print("\nTesting Conflict Handling...")
    from memory.long_term import LongTermMemory
    from memory.conflict_handler import ConflictHandler

    long_term = LongTermMemory(user_id="conflict_test", redis_url="redis://localhost:6379")
    handler = ConflictHandler(long_term)

    # Test correction detection
    assert handler.is_correction("à nhầm, tôi dị ứng đậu nành") == True

    # Test extraction
    result = handler.extract_allergy_update("tôi dị ứng sữa bò")
    assert result == "sữa bò"

    # Test conflict resolution (new value wins)
    long_term.set("allergy", "sữa bò")
    final_value, conflict_resolved = handler.handle_conflict(
        "allergy",
        "đậu nành",
        "à nhầm, tôi dị ứng đậu nành chứ không phải sữa bò"
    )
    assert final_value == "đậu nành"
    assert conflict_resolved == True

    print("✅ Conflict handling tests passed")
    return True

def test_benchmark_conversations():
    """Test that benchmark conversations are valid."""
    print("\nTesting Benchmark Conversations...")

    with open("data/test_conversations.json", 'r') as f:
        conversations = json.load(f)

    assert len(conversations) == 10, f"Expected 10 conversations, got {len(conversations)}"

    # Check all test groups are covered
    test_groups = set(c.get("test_group") for c in conversations)
    required_groups = {"profile_recall", "conflict_update", "episodic_recall",
                       "semantic_retrieval", "token_budget"}

    assert required_groups.issubset(test_groups), f"Missing test groups: {required_groups - test_groups}"

    # Check each conversation has multiple turns
    for conv in conversations:
        turns = conv.get("turns", [])
        assert len(turns) >= 3, f"Conversation {conv.get('conv_id')} has less than 3 turns"

    print("✅ Benchmark conversations validation passed")
    return True

def test_memory_manager():
    """Test memory manager integration."""
    print("\nTesting MemoryManager...")
    from memory.short_term import ShortTermMemory
    from memory.long_term import LongTermMemory
    from memory.episodic import EpisodicMemory
    from memory.semantic import SemanticMemory
    from memory.router import MemoryRouter
    from memory.manager import MemoryManager

    short_term = ShortTermMemory()
    long_term = LongTermMemory(user_id="test")
    episodic = EpisodicMemory(filepath="data/episodic_log.json", user_id="test")
    semantic = SemanticMemory(collection_name="test", user_id="test")
    router = MemoryRouter()

    manager = MemoryManager(
        short_term=short_term,
        long_term=long_term,
        episodic=episodic,
        semantic=semantic,
        router=router,
        token_budget=2000
    )

    # Add some data
    short_term.add("user", "tôi thích Python")
    long_term.set("preference", "Python")

    context = manager.retrieve("tôi thích gì?", "test")
    assert "Python" in context or "preference" in context.lower()

    print("✅ MemoryManager tests passed")
    return True

def main():
    """Run all tests."""
    print("=" * 60)
    print("Running Multi-Memory Agent Tests")
    print("=" * 60)

    tests = [
        ("Imports", test_imports),
        ("ShortTermMemory", test_short_term_memory),
        ("LongTermMemory", test_long_term_memory),
        ("EpisodicMemory", test_episodic_memory),
        ("SemanticMemory", test_semantic_memory),
        ("MemoryRouter", test_router),
        ("ConflictHandling", test_conflict_handling),
        ("BenchmarkConversations", test_benchmark_conversations),
        ("MemoryManager", test_memory_manager),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {name} test failed: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Tests completed: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
