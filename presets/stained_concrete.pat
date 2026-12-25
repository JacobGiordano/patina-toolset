# A cast concrete wall, 4 m wide, rain and soot running down from its top edge. Repeats left and right. Change these first:
holes  = 0.5                       # blow holes: 0.3 = good work, 1 = badly shaken
ties, across_down = [(0.5, 0.5)], (3, 3)      # tie holes: a grid, or a measured list with (1, 1)
joint  = 0.35                      # height of the joint between two pours, 0 = top
reach, dark = 0.35, 0.7            # how far the stains run down (of the width), how much they cover at the top
grey, dirt = "#a5a5a9", "#3b3735"

c = cast_concrete(holes=holes, ties=ties, repeat=across_down, joint_at=joint, seed=1)
w = water_stains(surface=c.tone, length=reach, strength=dark, seed=3)                                     # over the top edge
d = water_stains(source=c.drips, surface=c.tone, length=0.08, width=0.02, strength=0.5, seed=4)           # out of tie holes and the broken joint
wet  = max(w.out, d.out)

skin = mix(grey, dirt, wet) * (0.5 + c.tone)                                                              # the grain of the concrete shows through the stain
skin = mix(skin, "#403c3a", c.holes * 0.9)
material(relief=0.0075, tile="x", tile_size=4, base=surface(albedo=skin, roughness=0.86 - 0.1 * wet + 0.05 * c.sand, height=c.height))
