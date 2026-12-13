"""OODA node configurations and canonical directed-edge rules."""

from dataclasses import dataclass
from typing import Final, Iterator, Literal, TypeAlias


LayerName = Literal["OBS", "ORI", "DEC", "ACT"]
Edge: TypeAlias = tuple[str, str]

LAYER_ORDER: Final[tuple[LayerName, ...]] = (
    "OBS",
    "ORI",
    "DEC",
    "ACT",
)


@dataclass(frozen=True, slots=True)
class OODAConfiguration:
    """Positive node allocation across the four OODA layers."""

    observe: int
    orient: int
    decide: int
    act: int

    def __post_init__(self) -> None:
        field_values = {
            "observe": self.observe,
            "orient": self.orient,
            "decide": self.decide,
            "act": self.act,
        }

        for field_name, value in field_values.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer, got {value!r}."
                )

    @property
    def node_count(self) -> int:
        """Return the total number of nodes."""

        return self.observe + self.orient + self.decide + self.act

    @property
    def root_node(self) -> str:
        """Return the unique fixed root node."""

        return "OBS1"

    @property
    def configuration_tuple(self) -> tuple[int, int, int, int]:
        """Return the canonical OODA count tuple."""

        return (
            self.observe,
            self.orient,
            self.decide,
            self.act,
        )

    @property
    def counts_by_layer(self) -> dict[LayerName, int]:
        """Return node counts indexed by canonical layer name."""

        return {
            "OBS": self.observe,
            "ORI": self.orient,
            "DEC": self.decide,
            "ACT": self.act,
        }

    @property
    def nodes_by_layer(self) -> dict[LayerName, tuple[str, ...]]:
        """Return canonically named nodes for every OODA layer."""

        return {
            layer: tuple(
                f"{layer}{index}"
                for index in range(1, self.counts_by_layer[layer] + 1)
            )
            for layer in LAYER_ORDER
        }

    @property
    def canonical_nodes(self) -> tuple[str, ...]:
        """Return the fixed canonical node order."""

        nodes_by_layer = self.nodes_by_layer

        return tuple(
            node
            for layer in LAYER_ORDER
            for node in nodes_by_layer[layer]
        )


def iter_ooda_configurations(node_count: int) -> Iterator[OODAConfiguration]:
    """Yield all positive four-layer allocations in deterministic lexicographic order."""

    if type(node_count) is not int or node_count < 4:
        raise ValueError(
            "node_count must be an integer greater than or equal to 4."
        )

    for observe in range(1, node_count - 2):
        for orient in range(1, node_count - observe - 1):
            for decide in range(1, node_count - observe - orient):
                act = node_count - observe - orient - decide

                if act >= 1:
                    yield OODAConfiguration(
                        observe=observe,
                        orient=orient,
                        decide=decide,
                        act=act,
                    )


def layer_of_node(
    configuration: OODAConfiguration,
    node: str,
) -> LayerName:
    """Return the OODA layer containing a node."""

    for layer in LAYER_ORDER:
        if node in configuration.nodes_by_layer[layer]:
            return layer

    raise ValueError(
        f"Unknown node {node!r} for configuration "
        f"{configuration.configuration_tuple}."
    )


def generate_allowed_edges(
    configuration: OODAConfiguration,
) -> tuple[Edge, ...]:
    """Generate all legal directed edges in canonical order.

    Rules
    -----
    1. Self-loops are forbidden.
    2. Directed communication between different nodes in the same layer is allowed.
    3. Both directions may coexist inside the same layer.
    4. Forward cross-layer edges are allowed, including skipped layers.
    5. Backward cross-layer edges are forbidden.
    6. Other Observe nodes may point to the root OBS1.
    """

    nodes_by_layer = configuration.nodes_by_layer
    candidate_edges: list[Edge] = []

    for source_layer_index, source_layer in enumerate(LAYER_ORDER):
        source_nodes = nodes_by_layer[source_layer]

        for target_layer_index in range(
            source_layer_index,
            len(LAYER_ORDER),
        ):
            target_layer = LAYER_ORDER[target_layer_index]
            target_nodes = nodes_by_layer[target_layer]

            for source in source_nodes:
                for target in target_nodes:
                    if source == target:
                        continue

                    candidate_edges.append((source, target))

    node_position = {
        node: index
        for index, node in enumerate(configuration.canonical_nodes)
    }

    return tuple(
        sorted(
            candidate_edges,
            key=lambda edge: (
                node_position[edge[0]],
                node_position[edge[1]],
            ),
        )
    )