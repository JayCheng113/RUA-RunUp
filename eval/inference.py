"""Local (no network listener) equivalent of the TurboRUA standalone vLLM server."""

import inspect
import os
import time
import uuid

from .runtime import MODE, RUN, TEMP, THINK, read


def engine(path, slot):
    from turborua.rollout.vllm_patches import Fp32Modules
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from .agent import a

    Fp32Modules.export(list(a.fp32_modules))
    from omegaconf import OmegaConf

    opts = OmegaConf.to_container(a.engine_kwargs.vllm, resolve=True)
    if "enable_log_requests" not in inspect.signature(AsyncEngineArgs).parameters:
        opts.pop("enable_log_requests", None)
    assert set(a.fp32_modules) == {"visual", "A_log"}
    os.environ["NCCL_LAUNCH_ORDER_IMPLICIT"] = "0"
    args = AsyncEngineArgs(
        model=path,
        tokenizer=path,
        trust_remote_code=False,
        dtype=a.dtype,
        load_format="auto",
        tensor_parallel_size=1,
        distributed_executor_backend="mp",
        worker_extension_cls="turborua.rollout.worker_extension.TurboRUAVLLMWorkerExtension",
        max_model_len=a.max_model_len,
        max_num_seqs=a.max_num_seqs,
        max_num_batched_tokens=a.max_num_batched_tokens,
        enable_chunked_prefill=a.enable_chunked_prefill,
        enable_prefix_caching=a.enable_prefix_caching,
        enable_sleep_mode=False,
        logprobs_mode=a.logprobs_mode,
        enforce_eager=a.enforce_eager,
        gpu_memory_utilization=a.standalone_gpu_memory_utilization,
        limit_mm_per_prompt={"image": a.limit_images},
        seed=slot + a.seed,
        scheduling_policy=a.scheduling_policy,
        override_generation_config=dict(
            temperature=a.temperature,
            top_k=a.top_k,
            top_p=a.top_p,
            repetition_penalty=1.0,
            max_new_tokens=a.response_length,
        ),
        compilation_config=dict(cudagraph_mode="FULL_AND_PIECEWISE"),
        **opts,
    )
    return AsyncLLM.from_engine_args(args)


class Server:
    def __init__(self, backend, proc, stats, probe=False):
        self.backend = backend
        self.proc = proc
        self.stats = stats
        self.probe = probe

    async def generate(
        self, *, prompt_ids, sampling_params, image_data, mm_processor_kwargs, **kwargs
    ):
        from verl.workers.rollout.vllm_rollout.vllm_async_server import (
            TokenOutput,
            qwen2_5_vl_dedup_image_tokens,
        )
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        s = sampling_params.copy()
        assert (
            s["temperature"] == TEMP
            and s["top_p"] == 0.95
            and s["top_k"] == -1
            and "seed" in s
        )
        assert (
            s.get("max_tokens") <= 4096 and len(prompt_ids) + s["max_tokens"] <= 260096
        )
        s.pop("topk_log_probs", None)
        s["logprobs"] = 0 if s.get("logprobs") else None
        s["output_kind"] = RequestOutputKind.FINAL_ONLY
        if self.probe:
            s["max_tokens"] = 160
        inp = dict(
            prompt_token_ids=qwen2_5_vl_dedup_image_tokens(prompt_ids, self.proc),
            multi_modal_data=dict(image=image_data),
        )
        if mm_processor_kwargs:
            inp["mm_processor_kwargs"] = mm_processor_kwargs
        if self.probe:
            # Compile any kernels on first request, then measure a separate seeded request with the same cameras.
            pre = time.monotonic()
            async for z in self.backend.generate(
                prompt=inp,
                sampling_params=SamplingParams(**dict(s, max_tokens=20)),
                request_id=uuid.uuid4().hex,
            ):
                pass
            assert z.finished and z.outputs[0].token_ids
            self.stats["cold"] = time.monotonic() - pre
        start = time.monotonic()
        actual = SamplingParams(**s)
        assert actual.temperature == TEMP and actual.top_p == (
            1.0 if TEMP == 0 else 0.95
        )
        if self.probe:
            self.stats.update(
                temperature=actual.temperature,
                top_p=actual.top_p,
                think=THINK,
                mode=MODE,
            )
        async for r in self.backend.generate(
            prompt=inp, sampling_params=actual, request_id=uuid.uuid4().hex
        ):
            pass
        elapsed = time.monotonic() - start
        assert r.finished and len(r.outputs) == 1
        out = r.outputs[0]
        ids = list(out.token_ids)
        assert ids and out.finish_reason in ("stop", "length"), out.finish_reason
        self.stats["tokens"] += len(ids)
        self.stats["calls"] += 1
        self.stats["last_context"] = len(prompt_ids)
        if self.probe:
            self.stats.update(
                tps=len(ids) / elapsed, seconds=elapsed, images=len(image_data)
            )
            raise ProbeComplete
        lp = [v[i].logprob for i, v in zip(ids, out.logprobs)] if out.logprobs else None
        return TokenOutput(
            token_ids=ids,
            log_probs=lp,
            stop_reason="completed",
            num_preempted=getattr(out, "num_preempted", None) or 0,
            extra_fields={},
        )


class ProbeComplete(Exception):
    pass


async def warmup(slot, key, ii, path, folder):
    from .agent import Request

    start = time.monotonic()
    backend = engine(path, slot)
    loaded = time.monotonic() - start
    print("LOADED", slot, key, loaded)
    await backend.collective_rpc("check_fp32_modules", args=(["visual", "A_log"],))
    req = Request(path)
    stats = dict(
        key=key,
        slot=slot,
        tokens=0,
        calls=0,
        loaded=loaded,
        model_sha=read(RUN / "checked.json")["models"][key]["sha"],
    )
    try:
        await req.one(ii[0], Server(backend, req.p, stats, True), folder, key)
    except ProbeComplete:
        pass
    assert stats["images"] == 2 and stats["tps"] > 0 and stats["tokens"] > 0
    print("PROBED", stats)
    return req, backend, stats
