"""English prompts and loss targets. Numbers use mm and milliradians internally."""

import hashlib
import json

SYSTEM = (
    "Control the end effector in the robot base frame. Each turn gives a measured state and the current instruction. "
    "Return one incremental action in a single fenced json block. Always include arm.x, arm.y, arm.z in cm, "
    "arm.roll, arm.pitch, arm.yaw in radians and gripper.width. Vectors follow XYZ or roll, pitch, yaw order. "
    "Use zero for unchanged quantities. Measured width is the finger gap in cm. Command width is 1 to open, "
    "0 to hold and -1 to close. Direct commands specify changes. For absolute targets, subtract the latest "
    "measurement. Continue an earlier target only when requested. "
    "For pick-and-place waypoints, move to the waypoint in one command. With empty fingers, open if the measured gap "
    "is below the required gap, even during approach. Otherwise keep the gap until aligned, then close. "
    "With a payload, keep it secure while moving and open only when already at the waypoint. At alignment the object "
    "is between the fingers for pickup or supported for release. Use the measured state after each action."
)

KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
DIV = (10, 10, 10, 1000, 1000, 1000, 10)


def packed(v):
    return dict(arm=dict(zip(KEYS, v[:6])), gripper=dict(width=v[6]))


def numbers(a):
    return [v // d if v % d == 0 else v / d for v, d in zip(a, DIV[:6])] + [a[6]]


def answer(action, style):
    v = numbers(action)
    for i, k in enumerate(v):
        if k == 0 and (style == "decimal_all" or (style == "decimal_rotation" and 3 <= i <= 5)):
            v[i] = 0.0
    return chr(96) * 3 + "json\n" + json.dumps(packed(v)) + "\n" + chr(96) * 3


def user(state, command):
    return json.dumps(packed([k / d for k, d in zip(state, DIV)])) + "\n\n" + command


def vec(vals, d):
    return json.dumps([v / d if v % d else v // d for v in vals])


def instruction(event, rng):
    role = event["role"]
    a = event["a"]

    if role == "explicit":
        bits = []
        if any(a[:3]):
            bits.append(
                rng.choice(
                    [
                        "Move by",
                        "Translate the tool by",
                        "Shift the end effector by",
                        "Change the XYZ position by",
                    ]
                )
                + " "
                + vec(a[:3], 10)
                + " cm."
            )
        if any(a[3:6]):
            bits.append(
                rng.choice(
                    [
                        "Change roll, pitch and yaw by",
                        "Adjust the wrist angles by",
                        "Rotate by",
                    ]
                )
                + " "
                + vec(a[3:6], 1000)
                + " rad."
            )
        if a[6] == 1:
            bits.append(
                rng.choice(
                    [
                        "Open the gripper.",
                        "Open the fingers.",
                        "Fully open the gripper.",
                    ]
                )
            )
        if a[6] == -1:
            bits.append(
                rng.choice(
                    [
                        "Close the gripper.",
                        "Close the fingers.",
                        "Fully close the gripper.",
                    ]
                )
            )
        if not bits:
            bits.append(
                rng.choice(
                    [
                        "Hold the current pose and finger gap.",
                        "Hold all quantities unchanged.",
                    ]
                )
            )
        rng.shuffle(bits)
        return " ".join(bits)
    if role == "target":
        goal = event["goal"]
        if any(a[:3]):
            return (
                rng.choice(
                    [
                        "Move to",
                        "Set the tool position to",
                        "Bring the end effector to",
                        "Move the tool center to",
                    ]
                )
                + " "
                + vec(goal[:3], 10)
                + " cm."
            )
        return (
            rng.choice(
                [
                    "Set roll, pitch and yaw to",
                    "Adjust the wrist orientation to",
                    "Rotate the tool to",
                ]
            )
            + " "
            + vec(goal[3:6], 1000)
            + " rad."
        )
    if role == "correction":
        return rng.choice(
            [
                "Continue toward the same target using this measurement.",
                "Use the latest reading to reach the previous target.",
                "Resume motion toward the last target.",
                "Keep the same target and use the measured state.",
            ]
        )
    assert role == "grasp"
    head = rng.choice(
        [
            "Perform the next pick-and-place action.",
            "Follow the waypoint rule.",
            "Take one manipulation step.",
            "Execute one pick-and-place step.",
        ]
    )
    facts = [
        "Waypoint " + vec(event["goal"][:3], 10) + " cm.",
        "Required gap " + str(event["required"] / 10) + " cm.",
        "Payload held: " + ("yes." if event["held"] else "no."),
    ]
    rng.shuffle(facts)
    return " ".join([head] + facts)


# XYZ are integer millimetres. Euler angles are integer milliradians in multiples of 10.
BOUNDS = [(265, 710), (-270, 270), (45, 345), (-3140, 3140), (-700, 700), (-1350, 1350)]


def start(r):
    return [
        r.randint(360, 610),
        r.randint(-155, 155),
        r.randint(105, 265),
        r.choice([-1, 1]) * r.randint(255, 306) * 10,
        r.randint(-24, 24) * 10,
        r.randint(-60, 60) * 10,
    ]


def okay(p):
    return all(lo <= x <= hi for x, (lo, hi) in zip(p, BOUNDS)) and abs(p[3]) >= 2000


def shift(p, d):
    return [a + b for a, b in zip(p, d)]


def identity(seed):
    return hashlib.sha256(str(seed).encode()).hexdigest()[:16]
