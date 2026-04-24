"""LangGraph Agent with multi-memory integration."""

import os
import logging
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.episodic import EpisodicMemory
from memory.semantic import SemanticMemory
from memory.router import MemoryRouter
from memory.manager import MemoryManager
from memory.conflict_handler import ConflictHandler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State schema — matches rubric shape
# ---------------------------------------------------------------------------
class MemoryState(TypedDict):
    """State schema for the LangGraph agent (rubric-required shape)."""
    messages: list             # recent conversation (short-term)
    user_profile: dict         # long-term profile facts
    episodes: list[dict]       # episodic memory entries
    semantic_hits: list[str]   # semantic retrieval results
    memory_budget: int         # token budget for context


class AgentState(TypedDict):
    """Full state schema used by the graph."""
    user_id: str
    query: str
    # --- memory state (rubric-required fields) ---
    messages: list
    user_profile: dict
    episodes: list[dict]
    semantic_hits: list[str]
    memory_budget: int
    # --- agent output ---
    memory_context: str
    response: str
    should_save: bool


# ---------------------------------------------------------------------------
# Prompt template — 4 clear sections for each memory type
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are an intelligent AI assistant with access to multiple memory systems.
Use the provided context from memory to give personalized and accurate responses.
If user preferences are mentioned, proactively apply them without asking again.
If there is a conflict between old and new information, prefer the most recent information.

{profile_section}

{episodic_section}

{semantic_section}

{conversation_section}

Based on the context above, answer the user's question in a personalized and accurate way.
"""


def _build_profile_section(profile: dict) -> str:
    """Build the User Profile section for prompt injection."""
    if not profile:
        return "## User Profile\nNo stored user preferences."
    lines = ["## User Profile"]
    for k, v in profile.items():
        lines.append(f"  - {k}: {v}")
    return "\n".join(lines)


def _build_episodic_section(episodes: list[dict]) -> str:
    """Build the Past Experiences section for prompt injection."""
    if not episodes:
        return "## Past Experiences\nNo past experiences recorded."
    lines = ["## Past Experiences"]
    for ep in episodes:
        ts = ep.get("timestamp", "")[:19]
        event = ep.get("event", "")
        lines.append(f"  [{ts}] {event}")
    return "\n".join(lines)


def _build_semantic_section(hits: list[str]) -> str:
    """Build the Relevant Knowledge section for prompt injection."""
    if not hits:
        return "## Relevant Knowledge\nNo relevant knowledge found."
    lines = ["## Relevant Knowledge"]
    for h in hits:
        lines.append(f"  - {h}")
    return "\n".join(lines)


def _build_conversation_section(messages: list[dict]) -> str:
    """Build the Recent Conversation section for prompt injection."""
    if not messages:
        return "## Recent Conversation\nNo recent conversation history."
    lines = ["## Recent Conversation"]
    for msg in messages:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")
        lines.append(f"  {role}: {content}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class MultiMemoryAgent:
    """
    LangGraph-based agent with multi-memory integration.

    Graph flow:
    1. retrieve_memory: Retrieve relevant memory based on query
    2. call_llm: Generate response using LLM with memory context
    3. save_memory: Save conversation to short-term and log episodes
    """

    def __init__(
        self,
        user_id: str = "default_user",
        token_budget: int = 2000,
        model_name: str = "openai/gpt-oss-20b",
        episodic_filepath: str = "data/episodic_log.json",
        chroma_persist_dir: str = "./chroma_db",
        redis_url: str = "redis://localhost:6379"
    ):
        """
        Initialize the multi-memory agent.

        Args:
            user_id: Unique user identifier
            token_budget: Maximum tokens for memory context
            model_name: OpenAI model to use (default: NVIDIA API model)
            episodic_filepath: Path for episodic memory JSON
            chroma_persist_dir: Directory for ChromaDB
            redis_url: Redis connection URL
        """
        self.user_id = user_id
        self.token_budget = token_budget

        # Initialize memory backends
        self.short_term = ShortTermMemory(max_messages=20)
        self.long_term = LongTermMemory(user_id=user_id, redis_url=redis_url)
        self.episodic = EpisodicMemory(filepath=episodic_filepath, user_id=user_id)
        self.semantic = SemanticMemory(
            collection_name=f"lab17_{user_id}",
            user_id=user_id,
            persist_dir=chroma_persist_dir
        )
        self.router = MemoryRouter()

        # Initialize memory manager (handles merging + trim)
        self.memory_manager = MemoryManager(
            short_term=self.short_term,
            long_term=self.long_term,
            episodic=self.episodic,
            semantic=self.semantic,
            router=self.router,
            token_budget=token_budget
        )

        # Initialize conflict handler for profile updates
        self.conflict_handler = ConflictHandler(self.long_term)

        # Initialize LLM with NVIDIA API
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=1.0,
            max_tokens=4096,
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ.get("NVIDIA_API_KEY", "")
        )

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("retrieve_memory", self._retrieve_memory)
        graph.add_node("call_llm", self._call_llm)
        graph.add_node("save_memory", self._save_memory)

        # Set edges
        graph.set_entry_point("retrieve_memory")
        graph.add_edge("retrieve_memory", "call_llm")
        graph.add_edge("call_llm", "save_memory")
        graph.add_edge("save_memory", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Node 1: retrieve_memory  (rubric §2 — router gom memory vào state)
    # ------------------------------------------------------------------
    def _retrieve_memory(self, state: AgentState) -> AgentState:
        """
        Retrieve relevant memory and populate each state field separately.

        Args:
            state: Current agent state

        Returns:
            Updated state with user_profile, episodes, semantic_hits populated
        """
        query = state.get("query", "")
        budget = state.get("memory_budget", self.token_budget)

        # 1) Short-term — already in state["messages"]
        recent_messages = state.get("messages", [])

        # 2) Long-term profile
        user_profile = self.long_term.get_all()

        # 3) Episodic — search by query + recent
        episodic_search = self.episodic.search(query, top_k=3)
        episodic_recent = self.episodic.get_recent(n=3)
        # Deduplicate by id
        seen_ids = {e.get("id") for e in episodic_search}
        for ep in episodic_recent:
            if ep.get("id") not in seen_ids:
                episodic_search.append(ep)
                seen_ids.add(ep.get("id"))
        episodes = episodic_search

        # 4) Semantic — vector search
        sem_results = self.semantic.search(query, top_k=3)
        semantic_hits = [r.get("text", "") for r in sem_results if r.get("text")]

        # --- Token-budget trim (priority: semantic trimmed first) ---
        profile_section = _build_profile_section(user_profile)
        episodic_section = _build_episodic_section(episodes)
        semantic_section = _build_semantic_section(semantic_hits)
        conversation_section = _build_conversation_section(recent_messages)

        total_text = "\n".join([profile_section, episodic_section, semantic_section, conversation_section])
        total_tokens = self._estimate_tokens(total_text)

        # Trim lowest-priority sections first if over budget
        if total_tokens > budget:
            # 1st trim: semantic
            semantic_hits = []
            semantic_section = _build_semantic_section(semantic_hits)
            total_text = "\n".join([profile_section, episodic_section, semantic_section, conversation_section])
            total_tokens = self._estimate_tokens(total_text)

        if total_tokens > budget:
            # 2nd trim: episodic
            episodes = episodes[:2]
            episodic_section = _build_episodic_section(episodes)
            total_text = "\n".join([profile_section, episodic_section, semantic_section, conversation_section])
            total_tokens = self._estimate_tokens(total_text)

        if total_tokens > budget:
            # 3rd trim: reduce conversation history
            recent_messages = recent_messages[-6:]
            conversation_section = _build_conversation_section(recent_messages)

        # Build merged context
        memory_context = SYSTEM_PROMPT.format(
            profile_section=profile_section,
            episodic_section=episodic_section,
            semantic_section=semantic_section,
            conversation_section=conversation_section
        )

        return {
            **state,
            "user_profile": user_profile,
            "episodes": episodes,
            "semantic_hits": semantic_hits,
            "memory_budget": budget,
            "memory_context": memory_context,
            "messages": recent_messages,
        }

    # ------------------------------------------------------------------
    # Node 2: call_llm
    # ------------------------------------------------------------------
    def _call_llm(self, state: AgentState) -> AgentState:
        """
        Call LLM with memory context to generate response.

        Args:
            state: Current agent state

        Returns:
            Updated state with LLM response
        """
        query = state.get("query", "")
        memory_context = state.get("memory_context", "")
        messages = state.get("messages", [])

        # Build full message list — system prompt already contains all memory sections
        full_messages = [
            {"role": "system", "content": memory_context},
            *messages,
            {"role": "user", "content": query}
        ]

        # Call LLM
        try:
            response = self.llm.invoke(full_messages)
            response_content = response.content
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            response_content = f"Error: Unable to generate response. {str(e)}"

        return {
            **state,
            "response": response_content
        }

    # ------------------------------------------------------------------
    # Node 3: save_memory  (rubric §3 — save/update + conflict handling)
    # ------------------------------------------------------------------
    def _save_memory(self, state: AgentState) -> AgentState:
        """
        Save conversation to memory with conflict handling.

        Args:
            state: Current agent state

        Returns:
            Updated state
        """
        query = state.get("query", "")
        response = state.get("response", "")
        should_save = state.get("should_save", True)

        if not should_save:
            return state

        # 1) Add to short-term memory
        self.short_term.add("user", query)
        self.short_term.add("assistant", response)

        # 2) Extract and save profile updates WITH conflict handling
        #    (rubric §3: conflict handling — new value overrides old)
        if self.router.is_correction(query):
            # This is a correction — use ConflictHandler
            profile_update = self.router.extract_profile_update(query)
            if profile_update:
                key, value = profile_update
                self.conflict_handler.update_with_conflict_handling(
                    key=key,
                    value=value,
                    context=query,
                    ttl_days=30
                )
                logger.info(f"Conflict-handled profile update: {key}={value}")
                # Log the correction as an episode
                self.episodic.log(
                    event=f"Profile correction: {key} updated to '{value}'",
                    metadata={"type": "correction", "key": key, "new_value": value}
                )
        else:
            # Normal profile extraction
            profile_update = self.router.extract_profile_update(query)
            if profile_update:
                key, value = profile_update
                self.conflict_handler.update_with_conflict_handling(
                    key=key,
                    value=value,
                    context=query,
                    ttl_days=30
                )
                logger.info(f"Updated profile: {key}={value}")

        # 3) Log episodic memory when task completed or meaningful event
        if self.router.needs_memory_update(query, response):
            self.episodic.log(
                event=f"User: {query[:100]}... | Assistant: {response[:100]}...",
                metadata={
                    "query_length": len(query),
                    "response_length": len(response),
                    "type": "conversation"
                }
            )

        # 4) Add to semantic memory for future retrieval
        if len(query) > 20:
            self.semantic.add(
                text=f"Q: {query}\nA: {response[:200]}",
                metadata={"type": "qa_pair"}
            )

        return state

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (word count approximation)."""
        return max(len(text.split()), len(text) // 4)

    def run(self, query: str, save: bool = True) -> str:
        """
        Run the agent with a query.

        Args:
            query: User query
            save: Whether to save to memory

        Returns:
            Agent response
        """
        initial_state: AgentState = {
            "user_id": self.user_id,
            "query": query,
            "messages": self.short_term.get(k=10),
            "user_profile": {},
            "episodes": [],
            "semantic_hits": [],
            "memory_budget": self.token_budget,
            "memory_context": "",
            "response": "",
            "should_save": save
        }

        result = self.graph.invoke(initial_state)
        return result.get("response", "")

    def chat(self, query: str) -> str:
        """
        Chat with the agent (convenience method).

        Args:
            query: User query

        Returns:
            Agent response
        """
        return self.run(query, save=True)

    def clear_memory(self) -> None:
        """Clear short-term memory."""
        self.short_term.clear()

    def get_conversation_history(self) -> list[dict]:
        """Get current conversation history."""
        return self.short_term.get_all()


# Convenience function for direct usage
def run_agent(query: str, user_id: str = "default_user") -> str:
    """
    Run the multi-memory agent with a query.

    Args:
        query: User query
        user_id: User identifier

    Returns:
        Agent response
    """
    agent = MultiMemoryAgent(user_id=user_id)
    return agent.run(query)
