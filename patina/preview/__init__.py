"""Preview side of patina: texture sheet, statistics, render-time warnings, A/B.

- ``material``: the adapter from an evaluation result to ``PreviewMaterial`` (the one place
  that knows the shape of the layer stack's result).
- ``stats``: channel statistics and the render-time W2xx warnings.
- ``gpu``: the wgpu shading passes (lit planes, sphere, channel tiles).
- ``sheet``: layout, labels, readout strip and the A/B sheet.
"""
