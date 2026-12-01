"""Test the layout that assigns each node its role in a knowledge graph."""

from kgeval.graph.layout import Layout, Role
from kgeval.graph.view import GraphView
from tests.factories import graph, node, relationship


def test_detection_reads_names_from_id_only_with_the_entity_base_label() -> None:
    marked = GraphView(graph(node("a", "__Entity__", "Person", name="Ada"))).layout
    unmarked = GraphView(graph(node("a", "Person", id="Ada"))).layout

    assert marked.name_keys == ("name", "title", "id")
    assert unmarked.name_keys == ("name", "title")


def test_detection_keeps_a_lone_entity_label_as_a_node_type_without_graphiti_episodes() -> None:
    assert GraphView(graph(node("a", "Entity"))).layout.base_labels == frozenset()


def test_detection_keeps_node_types_named_like_lexical_or_community_labels() -> None:
    contracts = graph(
        node("ann", "Person", name="Ann"),
        node("deal", "Document", title="Contract 7"),
        node("club", "Community", name="Chess club"),
        relationship("signed", "ann", "SIGNED", "deal"),
        relationship("member", "ann", "MEMBER_OF", "club"),
    )

    layout = GraphView(contracts).layout

    # Read nodes as lexical only when they hold text or join nodes that do.
    assert (layout.lexical_labels, layout.community_labels) == (frozenset(), frozenset())
    assert layout.role(contracts.nodes[1]) is Role.ENTITY


def test_detection_keeps_the_overridden_fields_and_detects_with_their_keys() -> None:
    passages = graph(
        node("c", "Chunk", body="Ada worked with Babbage."),
        node("a", "Person", label="Ada"),
        relationship("h", "c", "HAS_ENTITY", "a"),
    )

    layout = GraphView(passages, Layout(text_keys=("body",), name_keys=("label",))).layout

    assert layout.lexical_labels == {"Chunk"}
    assert (layout.text_keys, layout.name_keys) == (("body",), ("label",))


def test_every_node_is_an_entity_without_base_labels() -> None:
    layout = GraphView(graph(node("p", "Person"), node("m", "Movie"))).layout

    assert layout.role(node("p", "Person")) is Role.ENTITY
    assert layout.role(node("x")) is Role.ENTITY


def test_lexical_role_wins_over_shared_base_labels() -> None:
    layout = Layout(lexical_labels=frozenset({"Chunk"}), base_labels=frozenset({"__KGBuilder__"}))

    assert layout.role(node("c", "Chunk", "__KGBuilder__")) is Role.LEXICAL
    assert layout.role(node("e", "Person", "__KGBuilder__")) is Role.ENTITY


def test_nodes_without_a_base_label_are_ignored_when_base_labels_exist() -> None:
    layout = Layout(base_labels=frozenset({"__Entity__"}))

    assert layout.role(node("b", "_Bloom_Perspective_")) is Role.OTHER


def test_node_types_leave_out_base_labels() -> None:
    layout = Layout(base_labels=frozenset({"__Entity__"}))

    assert layout.node_types(node("a", "Scientist", "__Entity__", "Person")) == (
        "Person",
        "Scientist",
    )


def test_layout_serializes_label_sets_in_sorted_order() -> None:
    layout = Layout(lexical_labels=frozenset({"Document", "Chunk", "Page"}))

    assert layout.model_dump(mode="json")["lexical_labels"] == ["Chunk", "Document", "Page"]
