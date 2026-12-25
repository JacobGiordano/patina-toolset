"""scan: a scanned surface set as a material source (registry entry), and the hidden
``stack_detail_normal`` node the layer stack uses for the scan's normal detail.

``scan(...)`` is owned by the language (``patina.lang.sig.PENDING["scan"]``, compiled by
``patina.lang.interp``): it makes one ``scan`` record (this bundle-like entry: no shader; the
evaluator turns it into an upload, ``patina.tex.scan.prepare_document``) and a ``surface`` over its
channels. Registering it here makes it available to recipes and gives its version.

``stack_detail_normal`` is the material normal of a stack that carries ``detail`` (a scan's normal
map minus what its height explains, internals 10.2): the same slope as
``normal_from_height`` plus the detail, DirectX convention, unit vector.
"""

from dataclasses import dataclass, field

from patina.core.registry import _GLOBAL, BundleDecl, Float, Gray, Vec2, Vec3, node
from patina.tex.scan import OUTPUTS

SCAN_DOC = ("A scanned surface set (albedo, roughness, displacement, normal, ao) from the scan root, "
            "as a surface with real physical units.")


@dataclass(eq=False)
class SourceDecl(BundleDecl):
    """A host-side source: no shader; the evaluator replaces the record by an upload before it
    runs anything. Listed and looked up like a bundle node; never iterated as a field node."""

    outputs: dict = field(default_factory=dict)
    default_output: str = "albedo"

    def output_ranges(self, params):  # the static range check knows nothing about scan data
        return None

    def describe(self) -> dict:
        d = super().describe()
        d.update({"outputs": dict(self.outputs), "source": True})
        return d


_GLOBAL.add_bundle(SourceDecl("scan", category="scan", version=1, doc=SCAN_DOC, module=__name__,
                              outputs=dict(OUTPUTS)))


@node(
    "stack_detail_normal", category="stack", version=1, hidden=True,
    inputs={"height": Gray, "detail": Vec2},
    outputs={"out": Vec3},
    params={"relief": Float(0.0, 0.5, default=0.01,
                            doc="one height unit as a fraction of the tile width (the material's relief)"),
            "aspect": Float(0.01, 100.0, default=1.0, doc="the tile's height divided by its width (from tile_size)")},
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="stack/stack_detail_normal.wgsl",
    reference="patina.tex.reference.stack_detail:stack_detail_normal",
    doc="Unit tangent normal (DirectX) of a height plus a slope detail: "
        "normalize(-relief * (N * slope_x(H) + detail.x), -relief * (N * slope_y(H) + detail.y) / aspect, 1).",
)
def stack_detail_normal(ctx, height, detail, relief): ...


# atlas materials ignore the detail (their normal is atlas_normal on the mesh frame); scans are
# refused in asset recipes (E303), so this node never runs on an atlas
stack_detail_normal.decl.atlas_note = ("a tiling-material normal; atlas materials use the mesh's tangent "
                                       "frame and have no scan detail")
