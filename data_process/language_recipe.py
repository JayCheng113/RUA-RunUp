"""Fixed draws for the published joint language curriculum.

GRIP_COUNTS gives the original per-update prior for open, close and hold
across all commands and on grasp turns. DRAWS stores the template, random
seed, distractor draw, seven formatting styles (integer, decimal rotation,
decimal all) and number of waypoint revisions. None means joint selection.
No dialogue, pose or action is stored here.
"""

GRIP_COUNTS = (
    ([5, 5, 54], [0, 0, 0]),
    ([3, 3, 58], [0, 1, 0]),
    ([5, 5, 54], [0, 2, 0]),
    ([6, 7, 51], [1, 2, 0]),
    ([9, 4, 51], [4, 0, 0]),
    ([6, 5, 53], [4, 1, 0]),
    ([8, 4, 52], [5, 1, 0]),
    ([9, 5, 50], [5, 2, 0]),
    ([7, 4, 53], [3, 1, 5]),
    ([8, 4, 52], [4, 3, 3]),
    ([6, 2, 56], [4, 1, 6]),
    ([10, 4, 50], [6, 1, 5]),
    ([9, 2, 53], [7, 1, 5]),
    ([7, 5, 52], [4, 4, 6]),
    ([4, 5, 55], [2, 1, 12]),
    ([7, 3, 54], [4, 2, 10]),
)
DRAWS = (
    (1, 20261222, 13, "RRRDIRR", None),
    (2, 20261222, 13, "RIRIRRR", None),
    (3, 20261222, 13, "RDRRIRR", None),
    (4, 20261222, 13, "IRRIRRR", None),
    (5, 20261222, 13, "RRRDRIR", None),
    (6, 20261222, 13, "IIRRRRR", None),
    (7, 20261222, 13, "RRDRRIR", None),
    (8, 20261222, 13, "IRIRRRR", None),
    (9, 20261222, 13, "RRDRIRR", None),
    (10, 20261222, 13, "IDRIRRR", None),
    (11, 20261222, 13, "RRRRRIR", None),
    (12, 20261222, 13, "IDIRRRR", None),
    (13, 20261222, 13, "RRRRRIR", None),
    (14, 20261222, 13, "IRIDRRR", None),
    (15, 20261222, 13, "RRRRRIR", None),
    (16, 20261222, 13, "IIDRRRR", None),
    (13, 202612237000, 107, "RRRRRIR", 2),
    (14, 202612238005, 107, "DIRIRRR", 4),
    (15, 202612239000, 107, "RRRRIRR", 4),
    (16, 202612240011, 107, "IIDRRRR", 7),
    (13, 202612241004, 107, "RRRRRIR", 2),
    (14, 202612242022, 107, "IIDRRRR", 4),
    (15, 202612243002, 107, "RRRRIRR", 4),
    (16, 202612244110, 107, "IDIRRRR", 7),
    (13, 202612245002, 13, "RRRRIRR", 2),
    (14, 202612246010, 15, "RIIDRRR", 4),
    (15, 202612247001, 18, "RRRRIRR", 4),
    (16, 202612248027, 18, "IRIDRRR", 7),
    (13, 202612249000, 4, "RRRRRIR", 2),
    (14, 202612250010, 8, "DIIRRRR", 4),
    (15, 202612251002, 17, "RRRRRIR", 4),
    (16, 202612252056, 10, "IDRIRRR", 7),
)
