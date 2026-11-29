"""Offline unit tests for AI/long_term_memory.py and MultiAgentWorkflow memory recall."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from AI.long_term_memory import LongTermPersonaMemory
import AI.multiAgent as multi_agent_module


def test_sync_validated_memories_filters_unranked_candidates(tmp_path: Path) -> None:
    """Verify sync_validated_memories ignores rank 0 candidates and embeds rank >= 1 lessons."""
    ltm = LongTermPersonaMemory(persist_dir=str(tmp_path / "mem_db"), min_rank=1)
    mock_db = MagicMock()

    sample_rows = [
        {"category": "general", "topic": "draft", "lesson": "Unvalidated candidate", "rank": 0},
        {"category": "coding", "topic": "pep8", "lesson": "Use class-based design", "rank": 2},
        {"category": "hardware", "topic": "gpu", "lesson": "Pin 11435 to CPU", "rank": 1},
    ]

    with patch.object(ltm, "_get_vector_db", return_value=mock_db):
        synced = ltm.sync_validated_memories(sample_rows)
        assert synced == 2
        mock_db.delete.assert_called_once()
        mock_db.add_documents.assert_called_once()
        added_docs = mock_db.add_documents.call_args.kwargs["documents"]
        assert len(added_docs) == 2
        assert "Use class-based design" in added_docs[0].page_content


def test_recall_returns_rank_sorted_lessons_and_handles_offline_errors(tmp_path: Path) -> None:
    """Verify recall orders semantic matches by rank descending and degrades cleanly on error."""
    ltm = LongTermPersonaMemory(persist_dir=str(tmp_path / "mem_db"))
    mock_db = MagicMock()
    mock_db.similarity_search_with_score.return_value = [
        (
            Document(
                page_content="[coding] style: Keep methods small",
                metadata={"category": "coding", "topic": "style", "lesson": "Keep methods small", "rank": 1},
            ),
            0.22,
        ),
        (
            Document(
                page_content="[coding] pep8: Predefine __init__ attributes",
                metadata={"category": "coding", "topic": "pep8", "lesson": "Predefine __init__ attributes", "rank": 4},
            ),
            0.18,
        ),
    ]

    with patch.object(ltm, "_get_vector_db", return_value=mock_db):
        hits = ltm.recall("How should I structure Python classes?", top_k=2)
        assert len(hits) == 2
        assert hits[0]["rank"] == 4
        assert hits[0]["lesson"] == "Predefine __init__ attributes"

    with patch.object(ltm, "_get_vector_db", side_effect=RuntimeError("Ollama 11435 offline")):
        assert ltm.recall("Any query") == []


def test_multi_agent_workflow_merges_semantic_memories_when_online(tmp_path: Path) -> None:
    """Verify MultiAgentWorkflow.respond merges LongTermPersonaMemory hits into initializeAgents."""
    with (
        patch.object(multi_agent_module, "LLM", return_value=MagicMock()),
        patch.object(multi_agent_module, "Agent", return_value=MagicMock()),
        patch.object(multi_agent_module, "Task", return_value=MagicMock()),
        patch.object(multi_agent_module, "Crew") as mock_crew_cls,
    ):
        mock_crew_cls.return_value.kickoff.return_value = "Response with long-term memory"
        workflow = multi_agent_module.MultiAgentWorkflow(
            target_dir=str(tmp_path), debug=False, web_search=False
        )
        semantic_hit = [
            {
                "category": "coding",
                "topic": "rag",
                "lesson": "Always sync modified files to ChromaDB",
                "memory_type": "semantic_recall",
                "rank": 3,
            }
        ]
        with (
            patch.object(workflow, "_search_query", return_value=None),
            patch.object(workflow.long_term_memory, "recall", return_value=semantic_hit),
            patch.object(workflow.agent, "initializeAgents", wraps=workflow.agent.initializeAgents) as spy_init,
        ):
            reply = workflow.respond("Update my RAG pipeline", offline=False)
            assert "Response with long-term memory" in str(reply)
            passed_memories = spy_init.call_args.kwargs["research_memories"]
            assert any(
                m["lesson"] == "Always sync modified files to ChromaDB" for m in passed_memories
            )
