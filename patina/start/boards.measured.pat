# Made-up values, in the form patina measure writes them, for a look at boards by itself
m_piece_color = by_place(wrap="x", values="""
#77736c #7d7a74 #726e68 #797670
#77736c #7d7a74 #726e68 #797670
#69645d #6f6a62 #645f58 #6b675f
#8a8781 #908e89 #85827c #8c8a84
#7b7771 #817e78 #76736c #7d7a74
#6d6861 #736f68 #68635c #6f6b64""").color
m_joint_color = by_place(wrap="x", values="#2b2926 #302d2a #272522 #2d2b28").color
m_piece_size = 0.1604
m_pieces = layout(units=128, wrap="x", edge=0, parts="""
box -154 1 282 20.6 h=1 c=#77736c
box -154 22.4 282 45 h=1 c=#7a766f
box -154 46.8 282 63.5 h=1 c=#6a655e
box -154 65.3 282 88.7 h=1 c=#8b8882
box -154 90.4 282 108.6 h=1 c=#7c7872
box -154 110.4 282 127 h=1 c=#6e6962""")
m_boxes = [(-154, 1, 282, 20.6, 119, 115, 108), (-154, 22.4, 282, 45, 122, 118, 111), (-154, 46.8, 282, 63.5, 106, 101, 94),
    (-154, 65.3, 282, 88.7, 139, 136, 130), (-154, 90.4, 282, 108.6, 124, 120, 114), (-154, 110.4, 282, 127, 110, 105, 98)]
m_spot_at = [(0.21, 0.09), (0.63, 0.27), (0.44, 0.31), (0.12, 0.6), (0.79, 0.62), (0.36, 0.78), (0.9, 0.93)]
m_spot_size = 0.02
m_units = 128                      # the width of the original in pixels: the unit of all places here
m_turns = 0                         # rotate90(x, turns=m_turns) turns a finished map the way the original stands
