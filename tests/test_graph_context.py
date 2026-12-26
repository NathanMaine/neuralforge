"""What the graph adds to a chat: true, readable, and cheap when it has nothing."""
from unittest.mock import patch

import pytest

from forge.graph.engine import GraphEngine
from forge.graph.models import NodeType
from forge.graph.store import GraphStore
from forge.layers.engine import get_context


@pytest.fixture
def engine(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path)))
    for name in ("Nora", "Omar", "Pia"):
        engine.add_expert(name)
    return engine


def _disagree(engine):
    engine.add_relationship("Nora", "Omar", "contradicts", topic="four-bit quantization",
                            summary="Nora calls it ready for production; Omar does not.")


def test_agreeing_with_someone_else_is_not_a_contradiction(engine):
    _disagree(engine)
    engine.add_relationship("Nora", "Pia", "agrees_with", topic="caching")

    found = engine.find_contradictions()
    assert len(found) == 1
    assert found[0].edge_a == found[0].edge_b


def test_agreement_and_disagreement_between_the_same_two_are_paired(engine):
    _disagree(engine)
    engine.add_relationship("Omar", "Nora", "agrees_with", topic="caching")
    engine.add_relationship("Pia", "Omar", "contradicts", topic="pruning")

    kinds = {(c.edge_a.edge_type.value, c.edge_b.edge_type.value)
             for c in engine.find_contradictions()}
    assert kinds == {("contradicts", "agrees_with"), ("contradicts", "contradicts")}


@pytest.mark.asyncio
async def test_the_model_is_told_who_disagrees_about_what(engine):
    _disagree(engine)
    context = await get_context("Is four-bit quantization good enough?", graph_engine=engine)

    assert ("Nora contradicts Omar on four-bit quantization: "
            "Nora calls it ready for production; Omar does not.") in context.layer_1


@pytest.mark.parametrize("question, found", [
    ("What does Omar think?", 1),
    ("four-bit", 1),
    ("How do I bake bread?", 0),
    ("Are romaromar and noranora related?", 0),  # not whole words
])
def test_a_question_finds_what_it_names(engine, question, found):
    _disagree(engine)
    assert len(engine.find_contradictions(question)) == found


def test_a_question_naming_a_concept_ranks_its_experts(engine):
    concept = engine.add_node(name="Graphs", node_type=NodeType.concept)
    engine.add_edge(source_id=engine.get_expert("Pia").id, target_id=concept.id,
                    edge_type="expert_in")
    ranked = engine.expert_authority("Who knows about graphs?")
    assert [(r.expert_name, r.edge_count) for r in ranked] == [("Pia", 1)]


def test_a_question_the_graph_knows_nothing_about_ranks_nobody_cheaply(engine):
    _disagree(engine)
    with patch.object(engine, "pagerank") as pagerank, \
         patch.object(engine.store, "get_node") as get_node:
        assert engine.expert_authority("How do I bake bread?") == []
        assert engine.find_contradictions("How do I bake bread?") == []
    pagerank.assert_not_called()
    get_node.assert_not_called()  # each one scans the whole node table


def test_scores_are_worked_out_once_per_graph(engine):
    concept = engine.add_node(name="Graphs", node_type=NodeType.concept)
    pia = engine.get_expert("Pia").id
    engine.add_edge(source_id=pia, target_id=concept.id, edge_type="expert_in")
    with patch("forge.graph.engine.nx.pagerank", return_value={pia: 0.5}) as compute:
        first = engine.expert_authority("graphs")
        assert engine.expert_authority("graphs") == first
        assert compute.call_count == 1
        engine.add_node(name="Trees", node_type=NodeType.concept)
        engine.expert_authority("graphs")
        assert compute.call_count == 2
