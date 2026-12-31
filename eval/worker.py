"""One vLLM replica per card, three independent episodes per serialized simulator pipe."""

import asyncio
import os
import sys
import threading
import time

from .inference import Server, warmup
from .runtime import RUN, claim, commit, interrupted, read, save, set_panel, target


class Serialized:
    def __init__(self, proc):
        self.lock = threading.Lock()
        self.proc = proc

    def call(self, *args):
        with self.lock:
            return self.proc.call(*args)


async def run(k, g, ready, gate, slots, probei, attempt):
    key = str(k)
    root = RUN / key / ("attempt-" + str(attempt)) / ("gpu-" + str(g))
    root.mkdir(exist_ok=True, parents=True)
    os.environ["TURBORUA_LOG_DIR"] = str(root)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(g)
    cfg = read(RUN / "checked.json")
    set_panel(cfg["episodes"])
    req, backend, stats = await warmup(g, key, [probei], cfg["models"][key]["path"], root / "probe")
    sims = []
    from .simulator import simulator, stop

    try:
        assert stats["last_context"] < 4096 and stats["calls"] == 1
        save(root / "ready.json", stats)
        os.write(ready, b"R")
        assert await asyncio.wait_for(asyncio.to_thread(os.read, gate, 1), timeout=1200) == b"G"
        os.close(gate)
        from turborua.envs.libero.env import LiberoEnv as Env

        for j in range((slots + 2) // 3):
            sims.append(simulator(Env, root / f"sim{j}"))
        assert all(await asyncio.gather(*(asyncio.to_thread(p.wait_ready, 300) for p in sims)))
        pipes = [Serialized(p) for p in sims]
        os.write(ready, b"S")
        os.close(ready)

        async def slot(j):
            while True:
                i = claim(k, g)
                if i is None:
                    return
                path = target(k, i)
                path.mkdir(exist_ok=True)
                # If a prior worker crashed, keep the incomplete files for diagnosis.
                for name in ("actions.jsonl", "native.json", "turn_stats.json"):
                    if (path / name).is_file():
                        (path / name).rename(path / (name + ".partial-" + str(time.time_ns())))
                state = dict(tokens=0, calls=0)
                server = Server(backend, req.p, state)
                started = time.time()
                try:
                    r = await req.one(i, server, path, key, pipes[j % len(pipes)])
                except BaseException as exc:
                    interrupted(k, i, type(exc).__name__)
                    raise
                r.update(
                    index=i,
                    gpu=g,
                    requests=state["calls"],
                    raw_tokens=state["tokens"],
                    model_sha=stats["model_sha"],
                    started_at=started,
                    finished_at=time.time(),
                )
                commit(k, g, i, r)
                print("SCORE", k, g, i, r["success"], r["raw_tokens"], r["reason"])

        outcome = await asyncio.gather(*(slot(j) for j in range(slots)), return_exceptions=True)
        for y in outcome:
            if isinstance(y, BaseException):
                raise y
    finally:
        await asyncio.gather(*(asyncio.to_thread(stop, p) for p in sims), return_exceptions=True)
        backend.shutdown()


if __name__ == "__main__":
    asyncio.run(run(*map(int, sys.argv[1:])))
