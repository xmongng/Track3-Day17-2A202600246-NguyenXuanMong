"""Benchmark Runner: Runs conversations with and without memory for comparison."""

import json
import logging
import os
from datetime import datetime
from typing import Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """
    Runs benchmark conversations to compare agent performance
    with and without memory systems.
    """

    def __init__(
        self,
        conversations_file: str = "data/test_conversations.json",
        results_file: str = "benchmark/benchmark_results.json"
    ):
        """
        Initialize benchmark runner.

        Args:
            conversations_file: Path to test conversations JSON
            results_file: Path to save results
        """
        self.conversations_file = conversations_file
        self.results_file = results_file
        self.conversations = self._load_conversations()
        self.results = []

    def _load_conversations(self) -> list[dict]:
        """Load test conversations from JSON file."""
        try:
            with open(self.conversations_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Conversations file not found: {self.conversations_file}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in {self.conversations_file}: {e}")
            return []

    def run_with_memory(self, conv: dict, agent) -> dict:
        """
        Run a single conversation with memory enabled.

        Args:
            conv: Conversation dict from test data
            agent: Agent instance to use

        Returns:
            Result dict with responses and metrics
        """
        responses = []
        tokens_used = 0

        for turn in conv.get("turns", []):
            query = turn.get("content", "")
            if query:
                # Run agent with memory
                response = agent.run(query, save=True)
                responses.append({
                    "query": query,
                    "response": response,
                    "memory_enabled": True
                })
                # Estimate tokens (4 chars per token approximation)
                tokens_used += len(query) + len(response or "")

        return {
            "conv_id": conv.get("conv_id"),
            "scenario": conv.get("scenario"),
            "responses": responses,
            "total_tokens": tokens_used // 4,  # Approximate
            "memory_enabled": True
        }

    def run_without_memory(self, conv: dict, agent) -> dict:
        """
        Run a single conversation without memory (fresh state each turn).

        Args:
            conv: Conversation dict from test data
            agent: Agent instance to use

        Returns:
            Result dict with responses and metrics
        """
        responses = []
        tokens_used = 0

        for turn in conv.get("turns", []):
            query = turn.get("content", "")
            if query:
                # Clear memory before each query to simulate no-memory state
                agent.clear_memory()
                response = agent.run(query, save=False)
                responses.append({
                    "query": query,
                    "response": response,
                    "memory_enabled": False
                })
                tokens_used += len(query) + len(response or "")

        return {
            "conv_id": conv.get("conv_id"),
            "scenario": conv.get("scenario"),
            "responses": responses,
            "total_tokens": tokens_used // 4,
            "memory_enabled": False
        }

    def run_all(self, agent_class, agent_kwargs: Optional[dict] = None) -> list[dict]:
        """
        Run all benchmark conversations.

        Args:
            agent_class: Class to instantiate for running conversations
            agent_kwargs: Optional kwargs for agent initialization

        Returns:
            List of all results
        """
        agent_kwargs = agent_kwargs or {}
        self.results = []

        for conv in self.conversations:
            logger.info(f"Running conversation {conv.get('conv_id')}: {conv.get('scenario')}")

            # Create fresh agent for each conversation
            agent_with = agent_class(**agent_kwargs)
            agent_without = agent_class(**agent_kwargs)

            # Run with memory
            result_with = self.run_with_memory(conv, agent_with)

            # Run without memory
            result_without = self.run_without_memory(conv, agent_without)

            # Combine results
            combined_result = {
                "conv_id": conv.get("conv_id"),
                "scenario": conv.get("scenario"),
                "description": conv.get("description", ""),
                "expected_behavior": conv.get("expected_behavior", ""),
                "test_group": conv.get("test_group", ""),
                "with_memory": result_with,
                "without_memory": result_without,
                "comparison": self._compare_results(result_with, result_without)
            }

            self.results.append(combined_result)

        self._save_results()
        return self.results

    def _compare_results(self, with_mem: dict, without_mem: dict) -> dict:
        """
        Compare results with and without memory.

        Args:
            with_mem: Result with memory enabled
            without_mem: Result without memory

        Returns:
            Comparison metrics
        """
        # Count responses
        with_responses = len(with_mem.get("responses", []))
        without_responses = len(without_mem.get("responses", []))

        # Simple comparison: check if responses differ (memory should make a difference)
        responses_differ = False
        if with_responses > 0 and without_responses > 0:
            with_resp = with_mem["responses"][0].get("response", "") if with_mem["responses"] else ""
            without_resp = without_mem["responses"][0].get("response", "") if without_mem["responses"] else ""
            responses_differ = with_resp != without_resp

        return {
            "with_memory_responses": with_responses,
            "without_memory_responses": without_responses,
            "token_difference": with_mem.get("total_tokens", 0) - without_mem.get("total_tokens", 0),
            "responses_differ": responses_differ
        }

    def _save_results(self) -> None:
        """Save results to JSON file."""
        Path(self.results_file).parent.mkdir(parents=True, exist_ok=True)
        with open(self.results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Saved benchmark results to {self.results_file}")

    def get_results(self) -> list[dict]:
        """Get current results."""
        return self.results


def run_benchmark():
    """Main function to run benchmark."""
    from agent import MultiMemoryAgent

    runner = BenchmarkRunner(
        conversations_file="data/test_conversations.json",
        results_file="benchmark/benchmark_results.json"
    )

    results = runner.run_all(
        agent_class=MultiMemoryAgent,
        agent_kwargs={
            "user_id": "benchmark_user",
            "token_budget": 2000,
            "model_name": "openai/gpt-oss-20b",
            "episodic_filepath": "data/episodic_log.json",
            "chroma_persist_dir": "./chroma_db",
            "redis_url": os.getenv("REDIS_URL", "redis://localhost:6379")
        }
    )

    print(f"Benchmark completed: {len(results)} conversations run")
    return results


if __name__ == "__main__":
    run_benchmark()
