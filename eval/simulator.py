"""Only deserialize replies from the local child simulator pipe."""

import pickle
import types

CMD = dict(
    arm=dict(x=1.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0), gripper=dict(width=0.0)
)


def simulator(env, folder):
    folder.mkdir(exist_ok=True, parents=True)
    (proc,), _ = env.setup_env(types.SimpleNamespace(log_dir=folder))
    proc.start()
    return proc


def call(proc, req):
    result = pickle.loads(proc.call(req, 180))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def stop(proc):
    proc.close()
    proc.wait_or_kill(6.0)
