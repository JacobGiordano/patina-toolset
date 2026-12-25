"""The material constructs as registry entries: surface, layer, below, material.

They are bundle nodes (internals 1.2 and section 10): the language owns their call shape
(``patina.lang.sig.PENDING``), and the evaluator expands them into field nodes before it dispatches
anything (``patina.core.stack.expand``). Registering them here is what makes them available to
recipes (no more E212) and gives their versions.
"""

from patina.core.registry import BundleDecl, _GLOBAL

for _name, _doc in (
    ("surface", "A bundle of material channels (albedo, roughness, metallic, height, emissive, "
                "opacity); channels left out are not touched by a layer."),
    ("layer", "One entry of material(layers=[...]): a surface blended over the stack under it by "
              "mask, opacity and a height mode."),
    ("below", "One channel of the stack under the current layer (below.height, below.albedo, ...)."),
    ("material", "The final material: base surface, layers, relief; finalizes height, normal and ao."),
):
    _GLOBAL.add_bundle(BundleDecl(_name, doc=_doc, module=__name__))
