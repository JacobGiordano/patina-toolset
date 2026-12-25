# Denim, 25 cm across: indigo yarn crammed over white, 2/1 twill, 21 threads per cm. Colour and height come from the fibres of the yarn
w     = weave(count=525, rows=510, pattern="twill", over=2, width=1.8, across_width=0.75, rough=0.7, fibres=12, twist=0.2, hairs=0.2, seed=1)
soft  = fbm(freq=4, octaves=5, gain=0.6, seed=5)
blue  = mix("#07080c", "#434b5e", w.tone)
white = mix("#aeaca4", "#fffff8", w.tone)
cloth = mix(blue, white, w.across) * (0.5 + 0.6 * w.height) * (0.85 + 0.3 * soft)
material(relief=0.0006, tile_size=0.25, base=surface(albedo=cloth, roughness=0.55 + 0.25 * w.fray, height=w.height))
