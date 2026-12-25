"""pile: carpet, plush, towel, fleece, artificial turf, strand by strand. Reference and full description: patina/tex/reference/pile.py."""

from patina.core.registry import Enum, Float, Gray, Id, Int, Seed, TestSpec, node
from patina.tex.reference.pile import KINDS


@node(
    "pile", category="pattern", version=1,
    outputs={"height": Gray, "id": Id, "tone": Gray, "gap": Gray}, default_output="height",
    params={
        "count": Int(2, 1024, default=24, doc="tufts per tile width: real ones are 1.5-3 mm apart in a carpet (160 on 25 cm), 1.5 mm in a towel, 5-8 mm in a rug or turf, 0.3 mm in velvet"),
        "kind": Enum(*KINDS, default="cut", doc="cut: every strand ends in a tip: plush carpet, velvet, fleece, artificial turf; loop: spun yarn that goes up and down again: towel, terry, loop-pile carpet"),
        "lean": Float(0.0, 1.0, default=0.4, doc="how far the tufts lie over (cut): 0 = upright, only tips are seen; 0.4 = walked on; 1 = lying, combed"),
        "angle": Float(0.0, 360.0, default=250.0, doc="the way they lie, degrees: 0 = right, 90 = up, 270 = down; the partings run along it"),
        "stray": Float(0.0, 1.0, default=0.4, doc="each its own way: 0 = combed, 0.4 = used, 1 = every way (towel, trodden rug)"),
        "clump": Float(0.0, 1.0, default=0.5, doc="tufts lie against each other in clumps, with dark partings between them: 0 = even, 0.5 = used carpet, 1 = matted"),
        "splay": Float(0.0, 1.0, default=0.6, doc="how far the bundle opened up: 0 = smooth straight strands (turf, new velvet), 0.6 = yarn that came apart, 1 = crimped wool, strands mix with the next tuft's"),
        "fibres": Int(2, 64, default=14, doc="strands drawn per tuft, each with its own fine hairs: 6 = blades of turf, coarse yarn; 14 = plies of a loop; 64 = wool"),
        "twist": Float(0.0, 1.0, default=0.3, doc="how far the strands wind round each other: 0 = straight (turf, fleece), 0.3 = plush, 0.6 = the yarn of a towel, 1 = hard-twisted (frieze, shag)"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="tufts of different height, thickness and shade: 0 = new, by machine"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/pile.wgsl", entry="main", reference="patina.tex.reference.pile:pile",
    ranges={"height": (0.0, 1.0), "tone": (0.0, 1.0), "gap": (0.0, 1.0)},
    tests=TestSpec(
        reference_tol=1e-3, reference_id_share=2e-3, reference_tie_share={"height": 2e-3, "tone": 2e-3, "gap": 2e-3},   # two strands equally high
        # 32 tufts leave 16 texels per tuft at 512 px: too few for its strands with more. Strands and hairs finer than a texel are there at
        # 2048 px and not at 512; measured, the worst case of each: height 0.0181, tone 0.0750, gap 0.0423; the means stay the same to 0.016, 0.01, 0.037
        res_limits={"count": 32},
        res_tol_outputs={"height": 0.021, "tone": 0.085, "gap": 0.05},
        skip=("seam",),
        skip_reason="id counts the tufts row by row, so the last and the first meet at the border with numbers far apart; "
                    "tests/test_pile.py checks the border of height, tone and gap"),
    doc="Pile: carpet, plush, velvet, a towel, fleece, artificial turf, strand by strand. Every tuft is a bundle of strands that leans its own way, "
        "lies against its neighbours and hides what is under it. height: 1 = the tallest tips, 0 = the backing; relief = 1.5 tufts deep: 1.5 / count. "
        "id: one per tuft, 0 where the bare backing shows. tone: colour with mix(dark, light, p.tone), strand by strand, dark at the root. gap: 1 down between the tufts: darker, "
        "dust and crumbs lie there. Loose hairs and lint on top: scratches.",
)
def pile(ctx, count, kind, lean, angle, stray, clump, splay, fibres, twist, uneven, seed): ...
