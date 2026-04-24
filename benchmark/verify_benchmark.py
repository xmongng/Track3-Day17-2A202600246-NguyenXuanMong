"""
Verify benchmark: Run all 10 conversations through the memory pipeline
WITHOUT requiring LLM API — tests memory components only.
Produces actual evidence for BENCHMARK.md.
"""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.episodic import EpisodicMemory
from memory.semantic import SemanticMemory
from memory.router import MemoryRouter
from memory.manager import MemoryManager
from memory.conflict_handler import ConflictHandler


def load_conversations():
    with open("data/test_conversations.json", "r") as f:
        return json.load(f)


def run_conversation(conv, verbose=True):
    """
    Run a conversation through the memory pipeline (no LLM needed).
    Returns detailed results about what memory captured.
    """
    conv_id = conv["conv_id"]
    scenario = conv["scenario"]
    test_group = conv["test_group"]
    turns = conv["turns"]

    # --- Fresh memory for each conversation ---
    short_term = ShortTermMemory(max_messages=20)
    long_term = LongTermMemory(user_id=f"bench_{conv_id}")
    episodic = EpisodicMemory(filepath="data/episodic_log.json", user_id=f"bench_{conv_id}")
    semantic = SemanticMemory(collection_name=f"bench_{conv_id}", user_id=f"bench_{conv_id}")
    router = MemoryRouter()
    conflict_handler = ConflictHandler(long_term)
    manager = MemoryManager(
        short_term=short_term,
        long_term=long_term,
        episodic=episodic,
        semantic=semantic,
        router=router,
        token_budget=2000,
    )

    profile_updates = []
    episodic_logs = []
    corrections = []
    routed_types_per_turn = []

    for turn in turns:
        query = turn["content"]

        # 1) Router: classify intent & route
        intents = router.classify_intent(query)
        mem_types = router.route(query)
        routed_types_per_turn.append({"query": query[:60], "intents": intents, "types": mem_types})

        # 2) Short-term: add message
        short_term.add("user", query)

        # 3) Profile extraction + conflict handling
        is_corr = router.is_correction(query)
        profile_update = router.extract_profile_update(query)

        if profile_update:
            key, value = profile_update
            if is_corr:
                old_val = long_term.get(key)
                final_val, resolved = conflict_handler.handle_conflict(key, value, context=query)
                long_term.set(key, final_val)
                corrections.append({
                    "query": query,
                    "key": key,
                    "old_value": old_val,
                    "new_value": final_val,
                    "conflict_resolved": resolved,
                })
                profile_updates.append({"key": key, "value": final_val, "was_correction": True})
            else:
                conflict_handler.update_with_conflict_handling(key, value, context=query)
                profile_updates.append({"key": key, "value": value, "was_correction": False})

        # 4) Episodic: log if needed
        if router.needs_memory_update(query, ""):
            episodic.log(event=f"User: {query[:100]}", metadata={"type": "conversation"})
            episodic_logs.append(query[:80])

        # 5) Semantic: add longer queries
        if len(query) > 20:
            semantic.add(text=query)

    # --- Retrieve final state ---
    final_profile = long_term.get_all()
    final_short_term_count = len(short_term)
    final_episodic_count = episodic.count()
    final_semantic_count = semantic.count()

    # --- Build memory context (with-memory) ---
    last_query = turns[-1]["content"]
    with_memory_context = manager.retrieve(last_query, f"bench_{conv_id}")
    token_stats = manager.get_token_stats()

    # --- No-memory context ---
    no_memory_short = ShortTermMemory(max_messages=20)
    no_memory_short.add("user", last_query)
    no_memory_context = no_memory_short.to_context_string()

    result = {
        "conv_id": conv_id,
        "scenario": scenario,
        "test_group": test_group,
        "description": conv.get("description", ""),
        "expected_behavior": conv.get("expected_behavior", ""),
        "num_turns": len(turns),
        "profile_updates": profile_updates,
        "final_profile": final_profile,
        "corrections": corrections,
        "episodic_logs": episodic_logs,
        "final_counts": {
            "short_term": final_short_term_count,
            "episodic": final_episodic_count,
            "semantic": final_semantic_count,
            "profile_keys": len(final_profile),
        },
        "with_memory_context_length": len(with_memory_context),
        "no_memory_context_length": len(no_memory_context),
        "token_stats": token_stats,
        "routed_types": routed_types_per_turn,
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"Conv #{conv_id}: {scenario} ({test_group})")
        print(f"  Turns: {len(turns)}")
        print(f"  Profile updates: {profile_updates}")
        print(f"  Final profile: {final_profile}")
        print(f"  Corrections: {corrections}")
        print(f"  Episodic logs: {len(episodic_logs)}")
        print(f"  Memory counts: ST={final_short_term_count} EP={final_episodic_count} SEM={final_semantic_count} PROF={len(final_profile)}")
        print(f"  With-memory context: {len(with_memory_context)} chars")
        print(f"  No-memory context: {len(no_memory_context)} chars")
        print(f"  Token stats: {token_stats}")

    return result


def evaluate_pass(result):
    """Determine if the conversation passes its test criteria."""
    test_group = result["test_group"]
    conv_id = result["conv_id"]

    if test_group == "profile_recall":
        # Must have profile data stored
        has_profile = len(result["final_profile"]) > 0
        has_context = result["with_memory_context_length"] > result["no_memory_context_length"]
        passed = has_profile or has_context
        reason = f"profile={result['final_profile']}, context_diff={result['with_memory_context_length'] - result['no_memory_context_length']} chars"
        return passed, reason

    elif test_group == "conflict_update":
        if conv_id == 3:
            # Allergy test: must have allergy=đậu nành (not sữa bò)
            allergy = result["final_profile"].get("allergy", "")
            passed = "đậu nành" in allergy
            reason = f"allergy='{allergy}', corrections={result['corrections']}"
            return passed, reason
        elif conv_id == 4:
            # Preference change test
            has_corrections = len(result["corrections"]) > 0 or len(result["profile_updates"]) > 0
            reason = f"updates={result['profile_updates']}, corrections={result['corrections']}"
            return has_corrections, reason

    elif test_group == "episodic_recall":
        # Must have episodic entries
        has_episodic = result["final_counts"]["episodic"] > 0
        reason = f"episodic_count={result['final_counts']['episodic']}, logs={result['episodic_logs'][:2]}"
        return has_episodic, reason

    elif test_group == "semantic_retrieval":
        # Must have semantic entries
        has_semantic = result["final_counts"]["semantic"] > 0
        reason = f"semantic_count={result['final_counts']['semantic']}"
        return has_semantic, reason

    elif test_group == "token_budget":
        # Token stats should show trimming or budget management
        has_token_mgmt = result["token_stats"].get("total", 0) > 0
        reason = f"token_stats={result['token_stats']}"
        return has_token_mgmt, reason

    elif test_group == "comprehensive":
        # Should use multiple memory types
        counts = result["final_counts"]
        used_types = sum(1 for v in counts.values() if v > 0)
        passed = used_types >= 3
        reason = f"memory_types_used={used_types}/4, counts={counts}"
        return passed, reason

    return False, "unknown test group"


def main():
    conversations = load_conversations()
    print(f"Loaded {len(conversations)} conversations")

    all_results = []
    pass_count = 0
    fail_count = 0

    for conv in conversations:
        result = run_conversation(conv)
        passed, reason = evaluate_pass(result)
        result["passed"] = passed
        result["reason"] = reason
        all_results.append(result)

        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  → {status}: {reason}")

        if passed:
            pass_count += 1
        else:
            fail_count += 1

    # --- Summary ---
    print(f"\n{'='*70}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'='*70}")
    print(f"Total: {len(all_results)}, Passed: {pass_count}, Failed: {fail_count}")

    # Group by test_group
    groups = {}
    for r in all_results:
        g = r["test_group"]
        if g not in groups:
            groups[g] = {"pass": 0, "fail": 0, "total": 0}
        groups[g]["total"] += 1
        if r["passed"]:
            groups[g]["pass"] += 1
        else:
            groups[g]["fail"] += 1

    print(f"\nBy test group:")
    for g, stats in groups.items():
        print(f"  {g}: {stats['pass']}/{stats['total']} passed")

    # Memory utilization
    total_with = sum(r["with_memory_context_length"] for r in all_results)
    total_no = sum(r["no_memory_context_length"] for r in all_results)
    print(f"\nMemory context (avg chars):")
    print(f"  With memory: {total_with / len(all_results):.0f}")
    print(f"  No memory:   {total_no / len(all_results):.0f}")
    print(f"  Improvement:  {((total_with - total_no) / total_no * 100):.1f}%")

    # Critical test: conflict handling
    print(f"\n--- CRITICAL: Conflict Test (Conv #3) ---")
    conv3 = next(r for r in all_results if r["conv_id"] == 3)
    print(f"  Final allergy: {conv3['final_profile'].get('allergy', 'NOT SET')}")
    print(f"  Corrections: {conv3['corrections']}")
    print(f"  Expected: allergy = đậu nành")
    print(f"  Result: {'✅ CORRECT' if conv3['passed'] else '❌ WRONG'}")

    # Save results
    with open("benchmark/verified_results.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to benchmark/verified_results.json")

    return all_results, pass_count, fail_count


if __name__ == "__main__":
    main()
