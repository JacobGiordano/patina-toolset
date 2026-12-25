# Measured from Patina's own driftwood (presets/driftwood.pat), for a look at wood_chips by itself

# brightness of each area without its small dark spots, linear light
m_tone = by_place(wrap="both", kind="brightness", values="""
x7c7a7a7b7f7b7d7b
x7e837f6b797b8983
x7985866881837c80
x80806f7d7f77756c
x7f8382897f647673
x82809083797b8182
x837c82776a767c76
x827b7f6c76747a83
""")

# the same range by a number: 0 = its darkest colour, 1 = its lightest
def m_range(x):
    return ramp(x, [(0, "#54483c"), (0.2, "#6d5d4d"), (0.45, "#867a6f"), (0.7, "#938d86"), (0.88, "#a09e9b"), (1, "#b8bab9")])

m_mean = 0.2021                    # the average of m_tone: m_tone / m_mean is 1 where it is as bright as on average
