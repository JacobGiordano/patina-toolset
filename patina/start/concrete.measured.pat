# Measured from Patina's own wall (presets/stained_concrete.pat), for a look at concrete by itself
m_tone = by_place(wrap="x", kind="brightness", values="""
x6474785d636f7a816b7a7853
x84828e7177728c8283888266
x909a92888a83808190928f87
x9ea29c90a6a1909e9d9ea0a3
xa3a4a49ea6a1a3a2a1a4a7a2
xa2a5a4a1a5a7a4a7a4a7a8a4
xa2a2a5a6a7a6a3a3a4a5a6a5
xa3a2a3a6a5a4a4a5a5a6a7a5
xa4a3a6a5a5a5a5a6a3a7aaa7
xa8a9a6a6a6a7a4a5a3a2a4a6
xa7a7a7a4a6aaa4a3a5a3a3a5
xa4a4a6a3a4a7a4a4a4a6a7a6
""")
m_skin = by_place(wrap="x", values="""
#686667717072747375646263666566706f707c7b7d8281836d6c6e7d7c7e787779595757
#8584878686888f8e9179787a7776787776788e8d9089898c8786898a8a8c89888b6c6b6d
#9393969a999d9494978a898c8b8a8d89888b8584878786899191949393968f8f928d8d90
#9c9c9fa09fa39a9a9e919194a3a3a79f9fa39090939b9b9e9a9a9d9c9c9f9e9ea1a09fa3
#a0a0a4a2a2a6a2a2a69b9b9fa6a6aa9f9fa39f9fa3a2a2a59f9fa3a2a2a6a5a5a99f9fa3
#a2a2a6a4a4a8a3a3a7a0a0a4a5a5a9a4a4a8a1a0a4a7a7aba4a4a8a6a6aaa8a8aca4a4a7
#a1a1a5a2a2a6a4a4a8a6a6aaa7a7aba6a6aaa2a2a6a3a3a7a4a4a8a5a5a9a5a5a9a5a5a9
#a3a3a7a1a1a5a4a4a8a5a5a9a5a5a9a4a3a7a4a4a8a5a5a9a4a4a8a6a6aaa7a7aba6a6aa
#a4a4a8a4a4a8a6a6aaa5a5a9a4a4a8a5a5a9a5a5a9a6a6aaa3a3a7a8a8acaaaaaea7a7ab
#a8a8aca9a9ada5a5a9a6a6aaa6a6aaa7a7aba4a4a8a4a4a8a3a3a7a2a2a6a4a4a8a6a6aa
#a7a7aba7a7aba7a7aba4a4a8a6a6aaaaaaaea4a4a8a2a2a6a5a5a9a3a3a7a3a3a7a5a5a9
#a3a3a7a4a4a8a6a6aaa4a4a8a4a4a8a7a7aba4a4a7a4a4a8a4a4a8a6a6aaa7a7aba7a7ab
""").color
def m_range(x):
    return ramp(x, [(0, "#818082"), (0.2, "#99999c"), (0.45, "#a3a3a6"), (0.7, "#a6a6aa"), (0.88, "#a8a8ad"), (1, "#adadb1")])

m_clean = 0.3828
m_spot_at = [(0.8340, 0.5020), (0.1660, 0.8340), (0.1660, 0.5020), (0.8340, 0.8340), (0.5020, 0.4980), (0.4980, 0.8340), (0.1699, 0.1660), (0.8340, 0.1660), (0.4980, 0.1660)]
m_spot_size = 0.0133
m_level_at = [0.3500]
