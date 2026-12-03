"""Placing nodes in the diagram.

Each node is drawn with its output box to its right, so a node occupies a
"footprint": the node, a gap, then the output box.  Layouts flow top to
bottom: a node goes below all of its predecessors, and footprints never
overlap.
"""

from typing import Dict, List, Tuple

from flowco.dataflow.dfg import DataFlowGraph, Geometry, Node

NODE_WIDTH = 160
NODE_HEIGHT = 80
OUTPUT_WIDTH = 240
OUTPUT_HEIGHT = 160

OUTPUT_GAP = 40  # between a node and its output box
H_GAP = 60  # between footprints in the same row
V_GAP = 80  # between rows
MARGIN = 40  # left/top edge of the diagram


def _size(g: Geometry | None, width: float, height: float) -> Tuple[float, float]:
    if g is None or g.width <= 0 or g.height <= 0:
        return width, height
    return g.width, g.height


def node_size(node: Node) -> Tuple[float, float]:
    return _size(node.geometry, NODE_WIDTH, NODE_HEIGHT)


def output_size(node: Node) -> Tuple[float, float]:
    return _size(node.output_geometry, OUTPUT_WIDTH, OUTPUT_HEIGHT)


def _footprint(node_wh, output_wh) -> Tuple[float, float]:
    (nw, nh), (ow, oh) = node_wh, output_wh
    return nw + OUTPUT_GAP + ow, max(nh, oh)


def _geometries(x, y, node_wh, output_wh) -> Tuple[Geometry, Geometry]:
    (nw, nh), (ow, oh) = node_wh, output_wh
    return (
        Geometry(x=x, y=y, width=nw, height=nh),
        Geometry(x=x + nw + OUTPUT_GAP, y=y, width=ow, height=oh),
    )


def _boxes(node: Node) -> List[Geometry]:
    boxes = [node.geometry]
    if node.output_geometry is not None:
        boxes.append(node.output_geometry)
    return [b for b in boxes if b.width > 0 and b.height > 0]


def _overlaps(a: Geometry, b: Geometry, pad: float) -> bool:
    return (
        a.x < b.x + b.width + pad
        and b.x < a.x + a.width + pad
        and a.y < b.y + b.height + pad
        and b.y < a.y + a.height + pad
    )


def place_new_node(
    dfg: DataFlowGraph,
    predecessors: List[str],
    node_wh: Tuple[float, float] = (NODE_WIDTH, NODE_HEIGHT),
    output_wh: Tuple[float, float] = (OUTPUT_WIDTH, OUTPUT_HEIGHT),
) -> Tuple[Geometry, Geometry]:
    """Geometry for a new node and its output box: below its predecessors
    (or in the top row if it has none), clear of every existing node and
    output box.  Existing nodes don't move."""
    preds = [p for p in (dfg.get_node(id) for id in predecessors) if p is not None]
    obstacles = [b for n in dfg.nodes for b in _boxes(n)]

    if preds:
        y = max(b.y + b.height for p in preds for b in _boxes(p)) + V_GAP
        x = min(p.geometry.x for p in preds)
    elif obstacles:
        y = min(b.y for b in obstacles)
        x = MARGIN
    else:
        return _geometries(MARGIN, MARGIN, node_wh, output_wh)

    width, height = _footprint(node_wh, output_wh)
    # Slide right until the footprint is clear.
    while True:
        spot = Geometry(x=x, y=y, width=width, height=height)
        blocking = [b for b in obstacles if _overlaps(spot, b, H_GAP / 2)]
        if not blocking:
            return _geometries(x, y, node_wh, output_wh)
        x = max(b.x + b.width for b in blocking) + H_GAP


def layout_dfg(dfg: DataFlowGraph) -> DataFlowGraph:
    """Lay out the whole diagram in rows, sources at the top.  Each node is
    one row below its deepest predecessor; within a row, nodes are ordered
    to sit under their predecessors."""
    if not dfg.nodes:
        return dfg

    order = dfg.topological_sort()
    nodes = {n.id: n for n in dfg.nodes}
    preds: Dict[str, List[str]] = {id: [] for id in order}
    for e in dfg.edges:
        if e.src in preds and e.dst in preds:
            preds[e.dst].append(e.src)

    rank: Dict[str, int] = {}
    for id in order:
        rank[id] = 1 + max((rank[p] for p in preds[id]), default=-1)
    rows: List[List[str]] = [[] for _ in range(max(rank.values()) + 1)]
    for id in order:
        rows[rank[id]].append(id)

    sizes = {id: (node_size(n), output_size(n)) for id, n in nodes.items()}
    feet = {id: _footprint(*sizes[id]) for id in nodes}
    center: Dict[str, float] = {}  # x center of each placed footprint
    placed: Dict[str, Tuple[Geometry, Geometry]] = {}

    y = MARGIN
    for r, row in enumerate(rows):
        if r == 0:
            # Keep the user's left-to-right order of the sources.
            row.sort(key=lambda id: nodes[id].geometry.x)
        else:
            # Sit under predecessors (barycenter), ties by current position.
            row.sort(
                key=lambda id: (
                    sum(center[p] for p in preds[id]) / len(preds[id]),
                    nodes[id].geometry.x,
                )
            )
        x = MARGIN
        for id in row:
            w, _ = feet[id]
            want = (
                sum(center[p] for p in preds[id]) / len(preds[id]) - w / 2
                if preds[id]
                else x
            )
            x = max(x, want)
            placed[id] = _geometries(x, y, *sizes[id])
            center[id] = x + w / 2
            x += w + H_GAP
        y += max(feet[id][1] for id in row) + V_GAP

    return dfg.update(
        nodes=[
            n.update(geometry=placed[n.id][0], output_geometry=placed[n.id][1])
            for n in dfg.nodes
        ]
    )
