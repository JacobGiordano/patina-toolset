# Made-up values, in the form patina measure writes them, for a look at painted_boards by itself
m_skin = by_place(wrap="x", ragged=0, values="""
#c9c8c0 #cccbc4 #c6c6bf #cac9c2
#c9c8c0 #cccbc4 #c6c6bf #cac9c2
#5b7280 #5f7685 #587080 #5c7382
#c9c8c0 #cccbc4 #c6c6bf #cac9c2
#c9c8c0 #cccbc4 #c6c6bf #cac9c2
#c5c5bd #c9c8c1 #c4c4bc #c8c7c0
#8d5f57 #92645b #8a5c55 #90625a
#8d5f57 #92645b #8a5c55 #90625a""").color
m_under = by_place(wrap="x", values="""
#8b8f8d #7f878a #8a8d8b #858b8c
#7d868a #8b8f8d #82898b #8b8f8d
#33444f #3a4c58 #31424d #394b56
#6b7c87 #8b8f8d #74828a #868c8c
#5d707c #66787f #6b7c87 #5f727d
#8a5c55 #8b8f8d #875a53 #8b8f8d
#4a2c28 #54332e #46292a #50302c
#3f2523 #4a2c28 #41282a #482b28""").color
m_lost = by_place(wrap="x", values="""
.02 .04 .02 .06 .03 .02
.05 .10 .04 .12 .20 .06
.03 .04 .10 .05 .03 .04
.15 .30 .10 .20 .45 .20
.45 .60 .35 .50 .70 .40
.08 .05 .12 .30 .10 .06
.12 .20 .10 .15 .30 .12
.40 .55 .30 .60 .45 .35""")
m_joint_color = by_place(wrap="x", values="#3a3f42 #33393d #2f2b29 #3d4144").color
m_pieces = layout(units=16, wrap="x", edge=0, parts="""
box -20 0.08 36 1.94 h=1
box -20 2.06 36 3.93 h=1
box -20 4.05 36 5.95 h=1
box -20 6.07 36 7.92 h=1
box -20 8.05 36 9.95 h=1
box -20 10.06 36 11.94 h=1
box -20 12.05 36 13.93 h=1
box -20 14.06 36 15.92 h=1""")

m_turns = 0                         # rotate90(x, turns=m_turns) turns a finished map the way the original stands
