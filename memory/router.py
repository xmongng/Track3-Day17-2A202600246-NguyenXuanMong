"""Memory Router: Rule-based intent classification for memory retrieval."""

import logging
import re
from typing import Literal

logger = logging.getLogger(__name__)

# Memory type constants
MemoryType = Literal["short_term", "long_term", "episodic", "semantic"]


class MemoryRouter:
    """
    Routes user queries to appropriate memory types based on intent.
    Uses rule-based keyword matching for classification.
    """

    # Intent patterns with associated memory types
    INTENT_PATTERNS = {
        "user_preference": [
            r"\bthích\b",           # like
            r"\bkhông thích\b",     # dislike
            r"\bprefer\b",          # prefer
            r"\bfavorite\b",        # favorite
            r"\bmuốn\b",            # want
            r"\bghét\b",            # hate
            r"\baliens\b",          # aliens (sounds like 'ghét' in Vietnamese accent)
            r"\bdị ứng\b",          # allergy
            r"\bthường dùng\b",     # usually use
            r"\bquen dùng\b",       # used to
        ],
        "factual_recall": [
            r"\blà gì\b",           # what is
            r"\bwhat is\b",
            r"\bgiải thích\b",      # explain
            r"\bexplain\b",
            r"\bhow does\b",
            r"\bhow to\b",
            r"\bcách\b",            # how to
            r"\bdefinition\b",
            r"\bđịnh nghĩa\b",      # definition
            r"\bnguyên lý\b",       # principle
            r"\bcơ chế\b",          # mechanism
        ],
        "experience_recall": [
            r"\blần trước\b",       # last time
            r"\bhôm qua\b",         # yesterday
            r"\bđã từng\b",         # ever did
            r"\bremember\b",
            r"\blast time\b",
            r"\btrước đây\b",       # before
            r"\btrước kia\b",       # in the past
            r"\bkỷ niệm\b",         # memory/experience
            r"\bđã học\b",          # learned
            r"\bđã hỏi\b",          # asked before
        ],
        "semantic_search": [
            r"\btìm kiếm\b",        # search
            r"\bsearch\b",
            r"\btìm thông tin\b",   # find info
            r"\bkiến thức\b",       # knowledge
            r"\bhiểu về\b",         # understand about
            r"\btìm hiểu\b",        # learn about
        ],
    }

    # Priority order for memory types (higher = more important)
    PRIORITY_ORDER: list[MemoryType] = [
        "short_term",      # Always included, highest priority
        "long_term",       # User preferences
        "episodic",        # Past experiences
        "semantic",        # General knowledge
    ]

    def __init__(self):
        """Initialize the memory router."""
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Compile regex patterns for efficiency."""
        self._compiled_patterns = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self._compiled_patterns[intent] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def classify_intent(self, query: str) -> list[str]:
        """
        Classify the intent of a user query.

        Args:
            query: User query string

        Returns:
            List of matched intent names
        """
        matched_intents = []
        query_lower = query.lower()

        for intent, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                if pattern.search(query_lower):
                    matched_intents.append(intent)
                    break  # One match per intent is enough

        return matched_intents if matched_intents else ["general"]

    def route(self, query: str) -> list[MemoryType]:
        """
        Determine which memory types to query for a given user query.

        Args:
            query: User query string

        Returns:
            List of memory types to query
        """
        intents = self.classify_intent(query)
        memory_types: set[MemoryType] = {"short_term"}  # Always include short-term

        for intent in intents:
            if intent == "user_preference":
                memory_types.add("long_term")
            elif intent == "factual_recall":
                memory_types.add("semantic")
            elif intent == "experience_recall":
                memory_types.add("episodic")
                memory_types.add("long_term")
            elif intent == "semantic_search":
                memory_types.add("semantic")

        # Return in priority order
        result = [t for t in self.PRIORITY_ORDER if t in memory_types]
        logger.debug(f"Query: {query[:50]}... -> Intents: {intents} -> Memory types: {result}")
        return result

    def needs_memory_update(self, query: str, response: str) -> bool:
        """
        Determine if this query-response pair should be saved to memory.

        Args:
            query: User query
            response: Agent response

        Returns:
            True if should save to episodic memory
        """
        # Save if user expressed preference or fact
        update_keywords = [
            "thích", "không thích", "prefer", "favorite",
            "dị ứng", "allergy", "always", "never",
            "muốn", "want", "need", "hate", "ghét"
        ]
        query_lower = query.lower()

        for keyword in update_keywords:
            if keyword in query_lower:
                return True

        return False

    def is_correction(self, query: str) -> bool:
        """
        Check if query indicates a correction/clarification.

        Args:
            query: User query

        Returns:
            True if query indicates correction
        """
        query_lower = query.lower()
        correction_keywords = [
            "nhầm", "sửa lại", "sửa thành", "thực ra", "thực sự",
            "actually", "correction", "i meant", "rather",
            "à nhầm", "à sửa", "à không phải",
            "đổi ý", "thay vì", "thay thế", "thay bằng",
            "không còn", "chuyển sang"
        ]
        for kw in correction_keywords:
            if kw in query_lower:
                return True
        return False

    def extract_profile_update(self, query: str) -> tuple[str, str] | None:
        """
        Extract potential profile update from query.
        Handles corrections where new value overrides old value.

        Args:
            query: User query

        Returns:
            Tuple of (key, value) if extractable, None otherwise
        """
        query_lower = query.lower()

        # --- Correction patterns ---

        # Pattern: "dị ứng X chứ không phải Y" → extract only X
        allergy_correction = re.search(
            r"(?:dị ứng)\s+(.+?)\s+(?:chứ không phải|không phải|thay vì)",
            query_lower
        )
        if allergy_correction:
            return ("allergy", allergy_correction.group(1).strip())

        # Pattern: "đổi ý ... muốn dùng X thay vì Y" or "muốn dùng X thay vì Y"
        change_mind_match = re.search(
            r"(?:đổi ý|chuyển sang).*?(?:muốn dùng|dùng|chọn|chuyển sang)\s+(.+?)(?:\s+thay vì|\s+thay bằng|\s+chứ không|\.|!|$)",
            query_lower
        )
        if change_mind_match:
            new_value = change_mind_match.group(1).strip()
            return ("preference", new_value)

        # Pattern: generic "A nhầm B" correction
        correction_match = re.search(
            r"(.+?)\s*(?:nhầm|sửa thành|rather|actually)\s+(.+?)(?:\s+chứ\b|\.|!|$|,)",
            query_lower
        )
        if correction_match:
            new_value = correction_match.group(2).strip()
            if any(kw in query_lower for kw in ["dị ứng", "allergy", "allergic"]):
                return ("allergy", new_value)
            elif any(kw in query_lower for kw in ["thích", "prefer", "favorite"]):
                return ("preference", new_value)
            else:
                return ("correction", new_value)

        # --- Normal profile extraction ---

        # Pattern: "muốn dùng X" → preference
        muon_match = re.search(
            r"(?:muốn dùng|muốn sử dụng|muốn chọn)\s+(.+?)(?:\s+cho\b|\.|!|$)",
            query_lower
        )
        if muon_match:
            return ("preference", muon_match.group(1).strip())

        # Pattern: "I like X" -> ("preference", "likes X")
        like_match = re.search(r"(?:thích|prefer|favorite)\s+(.+?)(?:\.|!|$)", query_lower)
        if like_match:
            return ("preference", f"likes {like_match.group(1).strip()}")

        # Pattern: "I am allergic to X"
        allergy_match = re.search(r"(?:dị ứng|allergic)\s+(?:với)?\s*(.+?)(?:\.|!|$)", query_lower)
        if allergy_match:
            return ("allergy", allergy_match.group(1).strip())

        # Pattern: "I don't like X" / "I hate X"
        dislike_match = re.search(r"(?:không thích|ghét|hate)\s+(.+?)(?:\.|!|$)", query_lower)
        if dislike_match:
            return ("dislike", dislike_match.group(1).strip())

        return None
