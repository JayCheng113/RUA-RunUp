"""Write two tiny procedural replays and their RGB images for schema smoke tests.

The frames are 512 x 512 diagrams. Use this fixture only to exercise the data
pipeline. All measurements, contacts and success flags come from this script.
"""

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path


def chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data))
    )


def frame(dest, state, object_xyz, side):
    rgb = bytearray()
    cx = 32 if side else 32 - int(state[1] * 3)
    cy = 32 if side else 12 + int((state[0] - 40) * 5)
    ox = cx + int(3 * (state[1] - object_xyz[1]))
    oy = cy + int((object_xyz[0] - state[0]) * 5)
    for y in range(64):
        for x in range(64):
            color = (211, 223, 231) if side else (226, 219, 212)
            if max(abs(x - ox), abs(y - oy)) <= 4:
                color = (234, 137, 40)
            if abs(y - cy) < 8 and abs(abs(x - cx) - int(state[6])) <= 1:
                color = (48, 61, 90)
            rgb.extend(color)
    pixels = b"".join(rgb[j : j + 3] * 8 for j in range(0, len(rgb), 3))
    rgb = b"".join(pixels[j : j + 1536] * 8 for j in range(0, len(pixels), 1536))
    key = hashlib.sha256(rgb).hexdigest()
    data = b"".join(b"\0" + rgb[k : k + 1536] for k in range(0, len(rgb), 1536))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", 512, 512, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
    (dest / (key + ".png")).write_bytes(png)
    return key


def make(root):
    dest = Path(root) / "images"
    dest.mkdir(exist_ok=True, parents=True)
    cases = []
    for branch in (False, True):
        r = dict(
            id="detour" if branch else "straight",
            src="synthetic",
            suite="Long",
            group="orange-block",
            task="Pick up the orange block.",
            validated=True,
            success=True,
            min_eval_distance_cm=10,
            turns=[],
        )
        if branch:
            r.update(reference_id="straight", fork_turn=1)
        state = [40, 0, 8, 3.1, 0, 0, 8]
        obj = [45, 0, 8]
        held = False

        def move(
            dx=0,
            dy=0,
            dz=0,
            dw=0,
            *,
            achieved=None,
            width=None,
            contact=False,
            probe=False,
            skill="approach",
        ):
            nonlocal state, held, obj
            command = [dx, dy, dz, 0, 0, 0, dw]
            after = [a + b for a, b in zip(state, command)]
            if achieved is not None:
                after[0] = achieved
            if width is not None:
                after[6] = width
            final = after[:3] if contact else obj
            images = [frame(dest, state, obj, side) for side in (False, True)]
            t = dict(
                state=state,
                action=command,
                after=after,
                images=images,
                objects={"block": dict(held=held, xyz=obj)},
                objects_after={"block": dict(held=contact, xyz=final)},
                skill=skill,
                supervised=True,
            )
            if probe:
                t.update(probes=["gap"], visible_pixels=81)
            r["turns"].append(t)
            state, held, obj = after, contact, final

        move(dx=4, achieved=42 if branch else 44)
        move(dx=3 if branch else 1, dy=2 if branch else 0)
        if branch:
            move(dw=-8, width=1, probe=True, skill="grasp")
            move(dw=7, skill="grasp")
            move(dy=-2)
        move(dw=-8, width=4, contact=True, probe=not branch, skill="grasp")
        move(dz=4, contact=True, skill="transfer")
        cases.append(r)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory
    out.mkdir(parents=True, exist_ok=False)
    with (out / "replays.jsonl").open("w", encoding="utf-8") as f:
        for record in make(out):
            f.write(json.dumps(record) + "\n")
