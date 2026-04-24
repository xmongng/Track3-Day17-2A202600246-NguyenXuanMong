"""Memory Manager: Merges results from multiple memory backends with token budget trimming."""

import logging
from typing import Optional
from .short_term import ShortTermMemory
from .long_term import LongTermMemory
from .episodic import EpisodicMemory
from .semantic import SemanticMemory
from .router import MemoryRouter

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Manages retrieval and merging of memory from multiple backends.
    Implements priority-based token budget trimming.

    Priority order (highest to lowest):
    1. Short-term (never trimmed)
    2. Long-term (trimmed last)
    3. Episodic (trimmed second-to-last)
    4. Semantic (trimmed first)
    """

    # Priority order for trimming (lower index = higher priority = trimmed later)
    PRIORITY_ORDER = ["short_term", "long_term", "episodic", "semantic"]

    def __init__(
        self,
        short_term: ShortTermMemory,
        long_term: LongTermMemory,
        episodic: EpisodicMemory,
        semantic: SemanticMemory,
        router: MemoryRouter,
        token_budget: int = 2000
    ):
        """
        Initialize memory manager.

        Args:
            short_term: Short-term memory instance
            long_term: Long-term memory instance
            episodic: Episodic memory instance
            semantic: Semantic memory instance
            router: Memory router instance
            token_budget: Maximum tokens in merged context
        """
        self.short_term = short_term
        self.long_term = long_term
        self.episodic = episodic
        self.semantic = semantic
        self.router = router
        self.token_budget = token_budget
        self._token_counts: dict[str, int] = {}

    def _count_tokens(self, text: str) -> int:
        """
        Estimate token count from text.
        Uses word count approximation (4 chars per token average).
        """
        # Simple approximation: 1 token ≈ 4 characters or 1 word
        return max(len(text.split()), len(text) // 4)

    def retrieve(
        self,
        query: str,
        user_id: str,
        types: Optional[list[str]] = None
    ) -> str:
        """
        Retrieve and merge memory from relevant backends.

        Args:
            query: User query
            user_id: User identifier
            types: Optional list of memory types to include

        Returns:
            Merged context string within token budget
        """
        # Determine which memory types to query
        if types is None:
            types = self.router.route(query)

        # Collect results from each memory type
        results = {}
        for mem_type in types:
            if mem_type == "short_term":
                results["short_term"] = self.short_term.to_context_string()
            elif mem_type == "long_term":
                results["long_term"] = self.long_term.to_context_string()
            elif mem_type == "episodic":
                results["episodic"] = self.episodic.to_context_string(n=5)
            elif mem_type == "semantic":
                results["semantic"] = self.semantic.to_context_string(query, top_k=3)

        # Merge and trim to budget
        merged = self._merge(results)
        trimmed = self._trim(merged, self.token_budget)
        return trimmed

    def retrieve_all(self, user_id: str) -> str:
        """
        Retrieve all memory types regardless of query.
        Used for comprehensive context building.

        Args:
            user_id: User identifier

        Returns:
            Merged context string within token budget
        """
        results = {
            "short_term": self.short_term.to_context_string(),
            "long_term": self.long_term.to_context_string(),
            "episodic": self.episodic.to_context_string(n=5),
            "semantic": self.semantic.to_context_string("", top_k=3)
        }
        merged = self._merge(results)
        return self._trim(merged, self.token_budget)

    def _merge(self, results: dict[str, str]) -> str:
        """
        Merge results from multiple memory sources.
        Order by priority (higher priority sections appear first).

        Args:
            results: Dict mapping memory type to content

        Returns:
            Merged context string
        """
        sections = []

        # Add sections in priority order
        for mem_type in self.PRIORITY_ORDER:
            if mem_type in results and results[mem_type]:
                content = results[mem_type]
                if mem_type == "short_term":
                    sections.append(f"## Current Conversation\n{content}")
                elif mem_type == "long_term":
                    sections.append(f"## User Preferences\n{content}")
                elif mem_type == "episodic":
                    sections.append(f"## Past Experiences\n{content}")
                elif mem_type == "semantic":
                    sections.append(f"## Relevant Knowledge\n{content}")

        return "\n\n".join(sections)

    def _trim(self, context: str, budget: int) -> str:
        """
        Trim context to fit within token budget.
        Lower priority sections are trimmed/removed first.

        Args:
            context: Merged context string
            budget: Token budget

        Returns:
            Trimmed context string
        """
        current_tokens = self._count_tokens(context)

        if current_tokens <= budget:
            self._token_counts = {"total": current_tokens, "trimmed": 0}
            return context

        logger.debug(f"Context ({current_tokens} tokens) exceeds budget ({budget}). Trimming...")

        # Parse sections
        sections = self._parse_sections(context)

        # Remove sections from lowest priority first
        for mem_type in reversed(self.PRIORITY_ORDER):
            if current_tokens <= budget:
                break

            if mem_type in sections:
                section_text = sections[mem_type]
                if section_text:
                    # Remove entire section
                    current_tokens -= self._count_tokens(section_text)
                    sections[mem_type] = ""
                    logger.debug(f"Trimmed section: {mem_type}")

        # Rebuild context
        result_sections = []
        for mem_type in self.PRIORITY_ORDER:
            if mem_type in sections and sections[mem_type]:
                content = sections[mem_type]
                if mem_type == "short_term":
                    result_sections.append(f"## Current Conversation\n{content}")
                elif mem_type == "long_term":
                    result_sections.append(f"## User Preferences\n{content}")
                elif mem_type == "episodic":
                    result_sections.append(f"## Past Experiences\n{content}")
                elif mem_type == "semantic":
                    result_sections.append(f"## Relevant Knowledge\n{content}")

        trimmed_context = "\n\n".join(result_sections)
        final_tokens = self._count_tokens(trimmed_context)

        self._token_counts = {
            "total": final_tokens,
            "original": current_tokens,
            "trimmed": current_tokens - final_tokens
        }

        logger.info(f"Trimmed context from ~{current_tokens} to {final_tokens} tokens")
        return trimmed_context

    def _parse_sections(self, context: str) -> dict[str, str]:
        """Parse context string into sections."""
        sections = {}
        current_section = None
        current_content = []

        for line in context.split("\n"):
            if line.startswith("## "):
                if current_section:
                    sections[current_section] = "\n".join(current_content).strip()
                section_name = line[3:].strip().lower().replace(" ", "_")
                # Map section names to memory types
                if "conversation" in section_name:
                    current_section = "short_term"
                elif "preference" in section_name:
                    current_section = "long_term"
                elif "experience" in section_name:
                    current_section = "episodic"
                elif "knowledge" in section_name:
                    current_section = "semantic"
                else:
                    current_section = section_name
                current_content = []
            else:
                if current_section:
                    current_content.append(line)

        if current_section:
            sections[current_section] = "\n".join(current_content).strip()

        return sections

    def get_token_stats(self) -> dict[str, int]:
        """Get token counting statistics from last operation."""
        return self._token_counts

    def add_to_short_term(self, role: str, content: str) -> None:
        """Convenience method to add to short-term memory."""
        self.short_term.add(role, content)

    def log_episode(self, event: str, metadata: Optional[dict] = None) -> None:
        """Convenience method to log an episode."""
        self.episodic.log(event, metadata)

    def update_profile(self, key: str, value: str, ttl_days: int = 30) -> None:
        """Convenience method to update user profile."""
        self.long_term.set(key, value, ttl_days)
