"""Diagram layout: nodes and their output boxes must never overlap."""

from itertools import combinations

from flowco.dataflow.dfg import DataFlowGraph, Edge, Geometry, Node, NodeKind
from flowco.dataflow.layout import layout_dfg, place_new_node


def node(id, x=0, y=0, w=0, h=0, out=None):
    return Node(
        id=id,
        kind=NodeKind.compute,
        pill=f"P-{id}",
        label=id,
        geometry=Geometry(x=x, y=y, width=w, height=h),
        output_geometry=out,
        predecessors=[],
        function_name=f"f_{id}",
        function_result_var=f"r_{id}",
    )


def graph(nodes, edges):
    preds = {n.id: [s for s, d in edges if d == n.id] for n in nodes}
    return DataFlowGraph(
        nodes=[n.model_copy(update={"predecessors": preds[n.id]}) for n in nodes],
        edges=[Edge(id=f"{s}-{d}", src=s, dst=d) for s, d in edges],
        version=0,
    )


def boxes(dfg):
    return [
        (n.id, kind, g)
        for n in dfg.nodes
        for kind, g in [("node", n.geometry), ("output", n.output_geometry)]
    ]


def overlap(a, b):
    return (
        a.x < b.x + b.width
        and b.x < a.x + a.width
        and a.y < b.y + b.height
        and b.y < a.y + a.height
    )


def assert_no_overlaps(dfg):
    for (ia, ka, a), (ib, kb, b) in combinations(boxes(dfg), 2):
        assert not overlap(a, b), f"{ia} {ka} overlaps {ib} {kb}: {a} / {b}"


def below(dfg, upper, lower):
    u, l = dfg[upper], dfg[lower]
    bottom = max(u.geometry.y + u.geometry.height, u.output_geometry.y + u.output_geometry.height)
    return l.geometry.y >= bottom


# The diagram from the bug report: what the old "Layout" button produced.
def welcome():
    return graph(
        [
            node("Step-1", 100, 100, 160, 80, Geometry(x=200, y=100, width=120, height=60)),
            node("Step-2", 200, 200, 160, 80, Geometry(x=300, y=200, width=120, height=60)),
            node("Step-3", 250, 320, 160, 80, Geometry(x=300, y=200, width=120, height=60)),
        ],
        [("Step-1", "Step-2"), ("Step-1", "Step-3")],
    )


def test_layout_separates_overlapping_nodes():
    dfg = layout_dfg(welcome())
    assert_no_overlaps(dfg)
    assert below(dfg, "Step-1", "Step-2") and below(dfg, "Step-1", "Step-3")
    # siblings share a row
    assert dfg["Step-2"].geometry.y == dfg["Step-3"].geometry.y


def test_layout_output_box_sits_right_of_its_node():
    dfg = layout_dfg(welcome())
    for n in dfg.nodes:
        assert n.output_geometry.x > n.geometry.x + n.geometry.width
        assert n.output_geometry.y == n.geometry.y


def test_layout_keeps_sizes_and_fills_in_missing_ones():
    dfg = layout_dfg(graph([node("a", 5, 5, 200, 90), node("b")], [("a", "b")]))
    assert (dfg["a"].geometry.width, dfg["a"].geometry.height) == (200, 90)
    assert dfg["b"].geometry.width > 0 and dfg["b"].output_geometry.width > 0
    assert_no_overlaps(dfg)


def test_layout_larger_graph():
    # diamond plus independent sources and a long chain
    ids = list("abcdefghij")
    edges = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("e", "f"), ("f", "g"), ("g", "h"), ("i", "d"), ("j", "h")]
    dfg = layout_dfg(graph([node(i) for i in ids], edges))
    assert_no_overlaps(dfg)
    for s, d in edges:
        assert below(dfg, s, d), f"{d} not below {s}"


def test_layout_empty_graph():
    dfg = graph([], [])
    assert layout_dfg(dfg) is dfg


def test_new_node_goes_below_predecessor_clear_of_everything():
    dfg = layout_dfg(welcome())
    geometry, output = place_new_node(dfg, ["Step-1"])
    new = node("new", geometry.x, geometry.y, geometry.width, geometry.height, output)
    full = graph(list(dfg.nodes) + [new], [("Step-1", "Step-2"), ("Step-1", "Step-3"), ("Step-1", "new")])
    assert_no_overlaps(full)
    assert below(full, "Step-1", "new")


def test_new_node_without_predecessors_is_clear():
    dfg = welcome()
    geometry, output = place_new_node(dfg, [])
    for _, _, b in boxes(dfg):
        assert not overlap(geometry, b) and not overlap(output, b)


def test_first_node_in_empty_graph():
    geometry, output = place_new_node(graph([], []), [])
    assert geometry.x >= 0 and geometry.y >= 0
    assert not overlap(geometry, output)
