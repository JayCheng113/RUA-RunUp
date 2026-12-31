"""One request at a time using the reference greedy engine and action protocol."""

import hashlib
import json
import os
import random
import uuid
from time import perf_counter

from .latency import DRAWER, REFERENCE, STEP, check, points, summarize
from .protocol import ROOT, read, sha
from .runtime import RUN, official, save


class FinishedHistory(Exception):
    """The last recorded observation has been consumed."""


def load_history(inputs, start, receipt):
    from PIL import Image

    folder = inputs / start["sample"]
    path = folder / "history.json"
    check(sha(path) == receipt[start["sample"]], "Prepared history changed")
    history = read(path)
    check(history["sample"] == start["sample"] and len(history["turns"]) == start["n"], "Wrong history")

    def observation(j):
        item = history["turns"][j]
        images = []
        for camera, digest in enumerate(item["rgb"]):
            with Image.open(folder / f"{j}-{camera}.png") as image:
                check(
                    image.size == (512, 512)
                    and image.mode == "RGB"
                    and hashlib.sha256(image.tobytes()).hexdigest() == digest,
                    f"Incorrect RGB input at turn {j + 1}",
                )
                images.append(image.copy())
        return dict(**item["result"], images=images)

    return history["turns"], observation


class Session:
    def __init__(self, request, backend, index, history=None):
        self.request = request
        self.backend = backend
        self.index = index
        self.records = []
        self.started = None
        self.history = history
        self.last_action = None

    def client(self, folder):
        from . import agent

        session = self

        class Measured(agent.Local):
            async def _rollout(self, uid, env_args, history, action):
                if session.history is None:
                    reply = await super()._rollout(uid, env_args, history, action)
                else:
                    from turborua.agent_loop.protocol import JsonBlockProtocol

                    turns, observation = session.history
                    j = len(session.records)
                    check(
                        action == session.last_action and env_args == official()[session.index],
                        "History diverged",
                    )
                    reply = observation(j)
                    text = JsonBlockProtocol.turn_text(reply["state"], agent.EnvironmentTool.REMINDER)
                    check(text == turns[j]["input"], "Wrong state or reminder")
                session.started = perf_counter()
                return reply

        return Measured(folder)

    async def generate(self, *, prompt_ids, sampling_params, image_data, mm_processor_kwargs, **kwargs):
        from turborua.agent_loop.protocol import JsonBlockProtocol
        from verl.workers.rollout.vllm_rollout.vllm_async_server import qwen2_5_vl_dedup_image_tokens
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        from . import agent

        j = len(self.records)
        check(
            self.started is not None and len(image_data) == 2 * (j + 1),
            "Expected one decision per observation",
        )
        params = sampling_params.copy()
        check(
            params["temperature"] == 0
            and params["top_p"] == 0.95
            and params["top_k"] == -1
            and "seed" in params,
            "Unexpected decoding configuration",
        )
        check(
            params["max_tokens"] <= 4096 and len(prompt_ids) + params["max_tokens"] <= 260096,
            "Invalid context",
        )
        params.pop("topk_log_probs", None)
        params.update(logprobs=0, output_kind=RequestOutputKind.FINAL_ONLY)
        prompt = dict(
            prompt_token_ids=qwen2_5_vl_dedup_image_tokens(prompt_ids, self.request.p),
            multi_modal_data={"image": image_data},
        )
        if mm_processor_kwargs:
            prompt["mm_processor_kwargs"] = mm_processor_kwargs
        sampling = SamplingParams(**params)
        check(sampling.temperature == 0 and sampling.top_p == 1.0, "Expected greedy decoding")
        sent = perf_counter()
        async for result in self.backend.generate(
            prompt=prompt, sampling_params=sampling, request_id=uuid.uuid4().hex
        ):
            pass
        received = perf_counter()
        check(result.finished and len(result.outputs) == 1, "Incomplete vLLM request")
        out = result.outputs[0]
        ids = list(out.token_ids)
        check(ids and out.finish_reason in ("stop", "length"), "Unexpected stop reason")
        lp = [x[token].logprob for x, token in zip(out.logprobs, ids)] if out.logprobs else None
        answer = self.request.t.decode(ids, skip_special_tokens=False)
        blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer)
        try:
            action = json.loads(blocks[0]) if len(blocks) == 1 else None
            JsonBlockProtocol.check_action(action, agent.LiberoEnv.SCHEMA)
        except (ValueError, TypeError):
            action = None
        end = perf_counter()
        row = dict(
            case=self.index,
            turn=j + 1,
            output_tokens=len(ids),
            context_tokens=len(prompt_ids),
            action=action,
            prepare_ms=(sent - self.started) * 1000,
            request_ms=(received - sent) * 1000,
            parse_ms=(end - received) * 1000,
            decision_ms=(end - self.started) * 1000,
        )
        self.started = None
        self.records.append(row)
        if self.history is not None:
            # Commit the measured output before reading the answer for the current turn.
            turns, _ = self.history
            archived = turns[j]["output"]
            reference = self.request.t.encode(archived, add_special_tokens=False)
            check(self.request.t.decode(reference) == archived, "Token round-trip failed")
            row.update(same_output_ids=int(ids == reference), archive_tokens=len(reference))
            if j == len(turns) - 1:
                raise FinishedHistory
            self.last_action = json.loads(JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(archived)[0])
            ids, lp = reference, None
        return agent.TokenOutput(
            token_ids=ids, log_probs=lp, stop_reason="completed", num_preempted=0, extra_fields={}
        )

    async def run(self, folder):
        check(await self.backend.reset_prefix_cache(), "Prefix cache reset failed")
        await self.backend.reset_mm_cache()
        await self.backend.reset_encoder_cache()
        try:
            result = await self.request.one(
                self.index,
                self,
                folder,
                str(STEP),
                proc=None if self.history is None else object(),
                client_factory=self.client,
            )
        except FinishedHistory:
            check(
                self.history is not None and len(self.records) == len(self.history[0]),
                "Incomplete history",
            )
            return self.records
        check(
            self.history is None and len(self.records) == result["assistant_turns"],
            "Premature episode end",
        )
        return dict(**result, index=self.index, decisions=self.records)


def schedule(starts):
    probes = [
        min(starts[j : j + 20], key=lambda s: abs(s["n"] - n))
        for j, n in zip(range(0, 80, 20), (6, 8, 12, 23))
    ]
    shuffled = starts.copy()
    random.Random(720).shuffle(shuffled)
    return probes, shuffled


async def measure(req, backend, inputs, starts, manifest):
    probes, sweep = schedule(starts)
    rows = []
    for group, batch in [("warm-1", probes), ("warm-2", probes), ("sweep", sweep)]:
        for start in batch:
            folder = RUN / group / start["sample"]
            history = load_history(inputs, start, manifest["histories"])
            records = await Session(req, backend, start["index"], history).run(folder)
            save(folder / "decisions.json", records)
            timed = [records[j] for j in points(len(records))]
            for actual, expected in zip(timed, start["points"], strict=True):
                for key in ("case", "turn", "context_tokens", "archive_tokens"):
                    check(actual[key] == expected[key], f"Wrong {key} for {start['sample']}")
            if group == "sweep":
                rows.extend(timed)
                print("Timed", len(rows), "of 320", flush=True)
    save(RUN / "timings.json", rows)
    return dict(
        source="new single-session measurements",
        invalid_actions=sum(r["action"] is None for r in rows),
        **summarize(rows),
    )


async def execute(kind, inputs, starts):
    import torch

    from .inference import warmup
    from .launch import audit

    check(torch.cuda.device_count() == 1, "Expose one GPU in CUDA_VISIBLE_DEVICES")
    if kind == "latency":
        manifest = read(inputs / "manifest.json")
        check(manifest["reference"] == sha(REFERENCE), "Run --prepare for this release")
    checked = audit()
    expected = read(ROOT / "dataset/model_manifest.json")["model.safetensors"]
    check(
        list(checked["models"]) == [str(STEP)] and checked["models"][str(STEP)]["sha"] == expected,
        "Use the published RunUp-4B model",
    )
    checked.update(single_session=dict(gpu=torch.cuda.get_device_name(0), max_in_flight=1, mode=kind))
    RUN.mkdir(parents=True, exist_ok=False)
    save(RUN / "checked.json", checked)
    os.environ["TURBORUA_LOG_DIR"] = str(RUN)
    req, backend, stats = await warmup(0, str(STEP), [0], os.environ["MODEL"], RUN / "warmup")
    try:
        save(RUN / "warmup.json", stats)
        cfg = backend.vllm_config
        check(
            cfg.parallel_config.tensor_parallel_size == 1
            and cfg.scheduler_config.max_num_seqs == 256
            and cfg.num_speculative_tokens == 0,
            "Use the unmodified reference engine",
        )
        if kind == "drawer":
            result = await Session(req, backend, DRAWER).run(RUN / "live")
            result.update(model_sha=expected)
            save(RUN / "live/result.json", result)
            info = {k: result[k] for k in ("index", "turns", "success", "seconds", "native_steps")}
        else:
            info = await measure(req, backend, inputs, starts, manifest)
        save(RUN / "summary.json", info)
        return info
    finally:
        backend.shutdown()
