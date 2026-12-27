"""A petrol pump of the 1950s, 1.75 m tall: the larger example of `patina guide shape`. Every part is a function; `--only nozzle` builds one alone.

    patina sheet examples/shapes/fuel_pump.py
"""

from patina.shape import *

RED, CREAM = "#8e1b16", "#d8cfb4"


def shell():
    """The bare body: one sheet from the plinth to the shoulder."""
    lines = [ring(wide, deep, z, square=5) for z, wide, deep in ((0.10, .524, .400), (0.16, .540, .416), (0.45, .548, .424), (0.80, .540, .416), (1.10, .524, .400), (1.25, .500, .380), (1.335, .444, .328), (1.365, .360, .248))]
    cage = Cage().rows(lines, closed=True).cap(lines[-1])
    return sheet(cage, sharp=80, hem=0.012)


WAIST = 0.885                                            # height of the line between red and cream
WINDOW = rect(0.38, 0.27, 0.05, at=(0, 0.335))           # on the front board, whose middle lies at z = 0.75
DOOR = rect(0.40, 0.54, 0.035, at=(0, -0.27))
VENT = rect(0.24, 0.075, 0.012, at=(0, -0.45))
PANEL = rect(0.38, 0.52, 0.030)                          # on the back board, whose middle lies at z = 0.50
LOUVRE = rect(0.26, 0.060, 0.010, at=(0, 0.16))


def build():
    detail(0.0004)
    m = Model()
    m.stuff("red", colour=RED, rough=0.36, coat=1)
    m.stuff("cream", colour=CREAM, rough=0.4, coat=1)
    m.stuff("dial", colour="#efe9d6", rough=0.6)
    m.stuff("ink", colour="#16120f", rough=0.6)
    m.stuff("globe", colour="#fff3dc", rough=0.3, glow=1.2)

    # what is pressed into the body: the step at the waist, the window's recess, the door with its ribs, the panel at the back
    body = shell()
    body = press(body, around(body, (0, 0, WAIST + 0.005)), step(0.004, 0.004))
    front = ground(body, look=(0, -1, 0), at=(0, 0, 0.75))
    body = press(body, front.line(WINDOW, closed=True), step(-0.022, 0.006))
    front = ground(body, look=(0, -1, 0), at=(0, 0, 0.75))                                           # anew, because the recess is deep
    back = ground(body, look=(0, 1, 0), at=(0, 0, 0.50))
    body = seam(body, front.line(DOOR, closed=True), 0.004)
    body = seam(body, back.line(PANEL, closed=True), 0.004)
    for x in (-0.12, 0.12):
        body = press(body, front.line([(x, -0.33), (x, -0.07)]), bead(0.018, 0.005))

    # what is cut: the vents, the window, and the body into its two colours
    body, _ = punch(body, front, VENT)
    body, _ = punch(body, back, LOUVRE)
    pane = grown(WINDOW, -0.027)                                                                     # its frame needs flat ground, away from the foot of the recess
    body, _ = punch(body, front, pane)
    lower, upper = cut(body, around(body, (0, 0, WAIST)))
    if lower.middle[2] > upper.middle[2]:
        lower, upper = upper, lower
    m.add("body_lower", lower, "cream")
    m.add("body_upper", upper, "red")

    vent(m, "vent", front, VENT)
    dials(m, front, pane)
    door(m, front)
    rear(m, back)
    trims(m, body)
    plinth(m)
    sign(m)
    hose(m, body)
    plates(m, body)
    return m


def vent(m, name, g, outline):
    m.add(f"{name}_room", dark_room(g, outline, deep=0.06))
    m.add(f"{name}_slats", slats(outline, 0.013, 0.0015, 0.015, lean=40).move(z=-0.006).over(g), "cream")
    m.add(f"{name}_frame", frame(outline, 0.008, 0.004, round=0.002).over(g), "chrome")


def rear(m, back):
    vent(m, "louvre", back, LOUVRE)
    m.add("panel_screws", [bolt(0.011, "cross", turn=37 * i, washer=True).on(back.place(x, y)) for i, (x, y) in enumerate([(x, y) for x in (-0.172, 0.172) for y in (-0.24, 0.0, 0.24)])], "steel")
    m.add("panel_warning", (plate(rect(0.13, 0.075, 0.006), 0.0015, 0.0005).of("dial") + (letters("DANGER", 0.017, 0.0006, weight=0.2).move(0, 0.013, 0.0014) + letters("DISCONNECT POWER", 0.0072, 0.0006).move(0, -0.008, 0.0014)
                             + letters("BEFORE OPENING", 0.0072, 0.0006).move(0, -0.021, 0.0014)).of("red")).move(0, 0.03).over(back))
    m.add("conduit", tube([(-0.15, 0.255, 0.02), (-0.15, 0.255, 0.16), (-0.15, 0.180, 0.16)], 0.012, bend=0.03) + (plate(circle(0.024), 0.008, 0.002).move(z=-0.004) + _hexed_nut(0.036)).on(back.place(0.15, -0.34)), "steel")


def dials(m, front, pane):
    """What one sees behind the window: a plate with two rows of number wheels and a small gauge, all lit from above."""
    at = front.place(0, 0.335)
    room = dark_room(front, pane, deep=0.055)
    m.add("dial_room", room)
    back = at.lift(-0.045)
    small = [rect(0.150, 0.044, 0.004, at=(-0.050, y)) for y in (0.052, -0.006)]
    face = plate(grown(pane - (0, 0.335), 0.012), 0.004, 0.001, holes=small)
    m.add("dial_face", face.on(back), "dial")
    wheels, figures, words = Part(), Part(), letters("THIS SALE", 0.011, 0.0008).move(-0.050, 0.083, 0.004) + letters("SAFE FOR 95 OCTANE", 0.0085, 0.0008).move(0.0, -0.099, 0.004)
    for row, digits in zip((0.052, -0.006), ("0472", "0318")):
        for i, d in enumerate(digits):
            x = -0.050 + (i - 1.5) * 0.036
            wheels += turned([(0, -0.016), (0.030, -0.016), (0.030, 0.016), (0, 0.016)], round=0.0015).turn(90, "y").move(x, row, -0.028)
            figures += letters(d, 0.026, 0.0008, weight=0.15).wrapped(0.030, axis="x").move(x, row, 0.002)
        words += letters(("LITRES", "TOTAL")[row < 0], 0.009, 0.0008).move(0.076, row, 0.004)
    m.add("dial_wheels", wheels.on(back), "plastic")
    m.add("dial_figures", figures.on(back), "dial")
    m.add("dial_words", words.on(back), "ink")
    m.add("dial_gauge", gauge(0.030, ticks=9, value=0.62).move(-0.085, -0.064, 0.003).on(back))
    m.add("dial_lamp", ball(0.011).both("x", at=0.026).move(0.0, -0.064, 0.008).on(back), "lens_red")
    m.add("dial_lamp_rims", turned([(0.011, 0), (0.015, 0), (0.015, 0.005), (0.011, 0.005), (0.011, 0)], round=0.001).both("x", at=0.026).move(0.0, -0.064, 0.003).on(back), "chrome")
    m.add("window_glass", plate(grown(pane, 0.004), 0.004).move(z=-0.0015).over(front), "glass")
    m.add("window_frame", frame(pane, 0.011, 0.007, round=0.003, lip=0.003).over(front), "chrome")
    x, y = np.max(pane, 0) + 0.0055
    m.add("window_screws", [bolt(0.0065, "cross", turn=50 * i).on(front.place(a, b).lift(0.0066)) for i, (a, b) in enumerate([(sx * 0.12, k) for k in (y, 0.67 - y) for sx in (-1, 1)] + [(x, 0.335), (-x, 0.335)])], "steel")


def door(m, front):
    m.add("door_hinges", [hinge(0.055, 0.0055, leaf=0.02).turn(90).on(front.place(-0.200, y)) for y in (-0.05, -0.45)], "steel")
    lock = turned([(0, 0), (0.016, 0), (0.016, 0.004), (0.012, 0.007), (0, 0.007)], round=0.0015) + plate(rect(0.003, 0.010), 0.0004).move(z=0.0072).of("dark")
    m.add("door_lock", lock.on(front.place(0.172, -0.20)), "chrome")
    m.add("door_handle", handle(0.10, 0.030, 0.0055).turn(90).on(front.place(0.172, -0.29)), "chrome")
    m.add("door_name", letters("METEOR", 0.052, 0.006, weight=0.2, round=0.002).turn(12).move(0, -0.13).over(front), "red")
    star = np.array([(math.sin(math.radians(36 * i)) * (0.036 if i % 2 == 0 else 0.0145), math.cos(math.radians(36 * i)) * (0.036 if i % 2 == 0 else 0.0145)) for i in range(10)])
    m.add("door_star", plate(star, 0.007, 0.002).move(0, -0.30).over(front), "red")


def trims(m, body):
    """Two chrome bands round the waist and a rubber seal where the body meets its plinth."""
    for z, k in ((WAIST, 1.0), (WAIST - 0.024, 0.6), (WAIST - 0.040, 0.6)):
        m.add("bands", tube(evenly(around(body, (0, 0, z)), step=0.012)[:-1], 0.007 * k, closed=True), "chrome")
    m.add("seal", tube(evenly(around(body, (0, 0, 0.108)), step=0.02)[:-1], 0.006, closed=True), "rubber")


def plinth(m):
    m.add("plinth", plate(rect(0.57, 0.444, 0.055), 0.105, 0.012).move(z=0.001), "paint_dark")
    foot = plate(rect(0.07, 0.05, 0.010), 0.010, 0.002, holes=[circle(0.006, at=(0.012, 0))]) + box(0.006, 0.05, 0.05, 0.002).move(-0.030)
    feet = foot.of("cast") + bolt(0.022, washer=True).move(0.012, 0, 0.010)
    m.add("plinth_feet", feet.move(0.3145, 0.13).both("y").both("x"))


def sign(m):
    """The lit globe on top: a round disc of milk glass in a chrome ring on a short neck."""
    m.add("sign_neck", turned([(0, 0), (0.075, 0), (0.075, 0.008), (0.050, 0.022), (0.040, 0.045), (0.050, 0.070), (0, 0.070)], round=[0, 0, 0.002, 0.012, 0.02, 0.004, 0], squash=0.75).move(z=1.362), "chrome")
    disc = turned([(0, -0.045), (0.09, -0.040), (0.150, -0.026), (0.165, 0), (0.150, 0.026), (0.09, 0.040), (0, 0.045)], round=[0, 0.05, 0.02, 0.01, 0.02, 0.05, 0]).turn(90, "x").move(z=1.590)
    m.add("sign_globe", disc, "globe")
    m.add("sign_ring", turned([(0.158, -0.012), (0.172, -0.012), (0.172, 0.012), (0.158, 0.012), (0.158, -0.012)], round=0.004).turn(90, "x").move(z=1.590), "chrome")
    side = ground(disc, look=(0, -1, 0), at=(0, 0, 1.590))
    word = letters("METEOR", 0.046, 0.003, weight=0.22).over(side) + letters("PREMIUM", 0.020, 0.002, weight=0.2).move(0, -0.062).over(side) + plate(rect(0.18, 0.005), 0.002).move(0, -0.040).over(side)
    m.add("sign_words", word + word.turn(180), "red")


def hose(m, body):
    """The nozzle in its holster on the left side, and the hose that hangs from the shoulder in a loop."""
    side = ground(body, look=(1, 0, 0), at=(0, 0, 0.72))
    seat = side.place(0.02, 0.0)
    plate_ = plate(rect(0.11, 0.24, 0.02), 0.016, 0.002).move(z=-0.010)                      # flat on a bulging wall: it reaches in, else one sees through behind it
    cup = sweep(rect(0.055, 0.004, 0.0015), curve([(0, 0.055, 0.004), (0, 0.030, 0.040), (0, -0.020, 0.058), (0, -0.065, 0.050), (0, -0.085, 0.004)], n=24), up=(0, 0, 1))
    screws = [bolt(0.010, turn=20 * i).move(x, y, 0.006) for i, (x, y) in enumerate(((-.042, -.105), (.042, -.105), (-.042, .105), (.042, .105)))]
    m.add("holster", ((plate_ + cup).of("cast") + join(screws)).on(seat))
    m.add("nozzle", nozzle().on(seat.lift(0.030)))
    top = land(body, (1, 0.09, 1.16), (-1, 0, 0))
    elbow = tube([(0, 0, 0), (0, 0, 0.045), (0, -0.06, 0.045)], 0.017, bend=0.02, inner=0.012) + _hexed_nut(0.052).move(z=0.004) + _hexed_nut(0.046).turn(90, "x").move(0, -0.050, 0.045)
    m.add("hose_elbow", (flange(0.034, 0.006, 4) + elbow.of("brass")).on(top))
    a = top.at + 0.045 * top.z - np.array([0, 0, 0.055])
    b = seat.at + np.array([0.030, 0.0, 0]) + np.array([0, -0.0, -0.128])
    way = curve([a, a + (0.012, 0, -0.10), (a[0] + 0.045, 0.115, 0.55), (a[0] + 0.055, 0.075, 0.33), (b[0] + 0.050, 0.020, 0.215), (b[0] + 0.040, -0.040, 0.28), (b[0] + 0.012, b[1] - 0.012, b[2] - 0.13), b], n=90)
    m.add("hose", tube(way, 0.0125), "rubber")
    for i, k in ((0, 1), (-1, -1)):
        q = way[:8] if k == 1 else way[-8:][::-1]
        m.add("hose_ends", bellows(q, 0.0165, 0.0015, 0.006), "rubber")


def _hexed_nut(d):
    return plate(ngon(6, d / 2 / math.cos(math.pi / 6), 0.002), 0.016, 0.002, holes=[circle(0.0168)])


def nozzle():
    """Lies in the drawing plane, its spout up (+y), its hose end down, its back towards the wall (z = 0)."""
    b = lambda y, z, a, c: np.c_[a * np.cos(np.linspace(0, 2 * np.pi, 20, False)), np.full(20, y), z + c * np.sin(np.linspace(0, 2 * np.pi, 20, False))][::-1]  # noqa: E731
    grip = loft([b(-0.125, 0, .015, .015), b(-0.10, 0, .017, .018), b(-0.06, 0, .016, .017), b(-0.02, 0, .018, .020), b(0.02, 0.002, .024, .028), b(0.055, 0.004, .023, .026), b(0.075, 0.006, .015, .016)])
    spout = tube([(0, 0.065, 0.006), (0, 0.13, 0.008), (0, 0.185, -0.018)], 0.0105, inner=0.008, bend=0.05)
    guard = tube([(0, -0.105, 0.012), (0, -0.095, 0.055), (0, 0.010, 0.060), (0, 0.040, 0.026)], 0.0045, bend=0.02)
    lever = sweep(rect(0.012, 0.004, 0.0015), curve([(0, 0.022, 0.024), (0, -0.015, 0.040), (0, -0.075, 0.038)], n=14), up=(0, 0, 1))
    collar = turned([(0.010, 0), (0.017, 0), (0.017, 0.014), (0.0125, 0.018), (0.010, 0.018), (0.010, 0)], round=0.0015).turn(-90, "x").move(0, 0.070, 0.006)
    cap = _hexed_nut(0.040).turn(90, "x").move(0, -0.120, 0)
    return (grip + guard).of("aluminium") + (spout + lever).of("steel") + (collar + cap).of("brass") + bolt(0.014, "slot").move(0, 0.035, 0.029)


def plates(m, body):
    """The right side: a small enamel sign with its rivets, a crank, and the maker's plate."""
    side = ground(body, look=(-1, 0, 0), at=(0, 0, 0.72))
    s = rect(0.20, 0.13, 0.010, at=(0, 0.03))
    m.add("notice", plate(s, 0.0025, 0.0008).over(side), "dial")
    m.add("notice_words", (letters("NO SMOKING", 0.020, 0.0007, weight=0.2).move(0, 0.058, 0.0024) + letters("STOP YOUR ENGINE", 0.0115, 0.0007).move(0, 0.025, 0.0024) + plate(rect(0.17, 0.0025), 0.0007).move(0, 0.041, 0.0024)
                           + letters("WHILE FILLING", 0.0115, 0.0007).move(0, 0.004, 0.0024)).over(side), "red")
    m.add("notice_rivets", [rivet(0.007).on(side.place(x, 0.03 + y).lift(0.0024)) for x in (-0.090, 0.090) for y in (-0.055, 0.055)], "steel")
    hub = turned([(0, 0), (0.032, 0), (0.032, 0.006), (0.018, 0.014), (0.015, 0.030), (0, 0.030)], round=0.002).of("cast")
    arm = sweep(rect(0.018, 0.008, 0.003), [(0, 0, 0.026), (0, -0.115, 0.034)], up=(0, 0, 1)).of("steel") + turned([(0, 0), (0.013, 0), (0.016, 0.03), (0.012, 0.062), (0, 0.066)], round=[0, 0.002, 0.01, 0.006, 0]).move(0, -0.108, 0.036).of("plastic")
    m.add("crank", (hub + arm.turn(35) + bolt(0.016).move(z=0.030)).on(side.place(0, -0.17)))
    m.add("maker", (plate(rect(0.09, 0.045, 0.004), 0.0015, 0.0005).of("brass") + letters("METEOR PUMPS", 0.0075, 0.0005).move(0, 0.008, 0.0014).of("dark_steel") + letters("NO 1957-0342", 0.006, 0.0005).move(0, -0.008, 0.0014).of("dark_steel")
                    + join([rivet(0.004).move(x, y, 0.0014).of("steel") for x in (-0.040, 0.040) for y in (-0.017, 0.017)])).move(0, -0.42).over(side))
