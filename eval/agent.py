"""Run the TurboRUA AgentLoop locally with a simulator pipe and one vLLM replica."""

import asyncio
import json
import time
import uuid

import turborua.models.qwen3_5.tool_parser  # noqa: F401  Register the action parser.
from omegaconf import OmegaConf
from transformers import AutoProcessor, AutoTokenizer
from turborua.agent_loop.agent_loop import ProgressTracker, TurboRUAAgentLoop
from turborua.agent_loop.dataset import EpisodeDataset
from turborua.agent_loop.repetition import CHUNK_TOKENS
from turborua.envs.libero.env import LiberoEnv
from turborua.envs.tool import EnvironmentTool
from turborua.sim.client import StatelessClient
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.tools.base_tool import BaseTool
from verl.workers.rollout.replica import TokenOutput

from .protocol import CONFIG
from .runtime import MODE, RUN, TEMP, THINK, official, read, save
from .simulator import CMD, call, simulator, stop

ProgressTracker.report_trajectory = staticmethod(lambda record: None)
cfg = OmegaConf.load(read(RUN / "checked.json")["source"])
a = cfg.actor_rollout_ref.rollout
assert (a.temperature, a.top_p, a.top_k, a.n, a.multi_turn.format) == (
    TEMP,
    0.95,
    -1,
    1,
    "qwen3_5",
)
assert (a.max_model_len, a.prompt_length, a.response_length, a.limit_images) == (
    260096,
    4096,
    256000,
    1016,
)
assert cfg.data.apply_chat_template_kwargs.enable_thinking is THINK
assert LiberoEnv.SEED == CONFIG["simulator_seed"]
assert CHUNK_TOKENS == CONFIG["max_generation_chunk"]
sampling = dict(
    temperature=a.temperature,
    top_p=a.top_p,
    top_k=a.top_k,
    repetition_penalty=1.0,
    logprobs=True,
    topk_log_probs=0,
)
name = "turborua.envs.libero.env.LiberoEnv"


class LoggedLoop(TurboRUAAgentLoop):
    # A lost simulator is an interrupted attempt. Resume it through the ledger.
    MAX_RESTARTS = 0

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        tail = self.tokenizer.decode(agent_data.prompt_ids[-24:])
        expected = "<think>\n" if THINK else "<think>\n\n</think>\n\n"
        assert tail.endswith(expected), (MODE, "wrong generation template", tail[-36:])
        assert sampling_params["temperature"] == TEMP
        t = time.monotonic()
        out = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        self.measures[-1]["sec"] = round(time.monotonic() - t, 5)
        return out

    async def _log_turn(self, agent_data):
        ids = list(agent_data.response_ids)
        sep = self.tokenizer.convert_tokens_to_ids("</think>")
        n = ids.index(sep) if THINK and sep in ids else len(ids) if THINK else 0
        pos = n + int(THINK and sep in ids)
        self.measures.append(
            dict(
                tokens=len(ids),
                thinking=n,
                answer=len(ids) - pos,
                unclosed=bool(THINK and sep not in ids),
            )
        )
        await super()._log_turn(agent_data)


class Local(StatelessClient):
    def __init__(self, folder):
        self.replay_by_uid = {}
        self.server_by_uid = {}
        self.folder = folder
        self.proc = None

    async def start(self):
        self.proc = simulator(LiberoEnv, self.folder)
        assert await asyncio.to_thread(self.proc.wait_ready, 180)

    async def _rollout(self, uid, env_args, history, action):
        return await asyncio.to_thread(
            call, self.proc, dict(env_args=env_args, history=history, action=action)
        )


class Tool(EnvironmentTool):
    def __init__(self, c):
        self.env_class = LiberoEnv
        self.client = c
        self.log_path = c.folder / "actions.jsonl"
        BaseTool.__init__(self, dict(type="native", env_class=name, log_dir=str(c.folder)), None)


class Request:
    def __init__(self, path):
        self.p = AutoProcessor.from_pretrained(path)
        self.t = AutoTokenizer.from_pretrained(path)
        assert self.t.chat_template and self.p.image_processor

    async def one(self, i, server, folder, key, proc=None, *, client_factory=Local):
        c = client_factory(folder)
        try:
            folder.mkdir(exist_ok=True, parents=True)
            if proc is None:
                await c.start()
            else:
                c.proc = proc
            loop = LoggedLoop(
                trainer_config=DictConfigWrap(cfg),
                server_manager=server,
                tokenizer=self.t,
                processor=self.p,
                dataset_cls=EpisodeDataset,
                data_config=DictConfigWrap(cfg.data),
                hf_model_type="qwen3_5",
                tools=ToolListWrap([Tool(c)]),
            )
            loop.measures = []
            env = official()[i]
            start = time.monotonic()
            result = await loop.run(
                sampling.copy(),
                raw_prompt=[],
                extra_info=dict(index=i, tool_selection=[name], env=json.dumps(env)),
                uid=uuid.uuid4().hex,
                global_steps=int(key),
                session_id=0,
            )
            sec = time.monotonic() - start
            e = loop.episode
            assert float(e.success) == result.reward_score
            assert len(e.actions) <= LiberoEnv.MAX_STEP_N_BY_SUITE[env["suite"]]
            assert len(loop.measures) == len(loop.turn_ends) and loop.measures
            save(folder / "turn_stats.json", loop.measures)
            m = dict(
                success=bool(e.success),
                reason=loop.end_reason.value,
                turns=e.num_chunks,
                native_steps=len(e.actions),
                mode=MODE,
                temperature=TEMP,
                thinking=THINK,
                thinking_tokens=sum(z["thinking"] for z in loop.measures),
                answer_tokens=sum(z["answer"] for z in loop.measures),
                unclosed=sum(z["unclosed"] for z in loop.measures),
                generation_seconds=round(sum(z["sec"] for z in loop.measures), 4),
            )
            save(folder / "native.json", e.record())
            return dict(
                **env,
                **m,
                tokens=int(sum(result.response_mask)),
                seconds=round(sec, 3),
                uid=e.uid,
                model=key,
                assistant_turns=len(loop.turn_ends),
                done=e.done,
            )
        finally:
            if c.proc and proc is None:
                await asyncio.to_thread(stop, c.proc)


class PromptProbe:
    """Exercise one valid command and a parse failure before scoring any case."""

    def __init__(self, t):
        self.t = t
        self.n = 0

    async def generate(self, **kwargs):
        n = self.n
        self.n += 1
        s = kwargs["sampling_params"]
        assert len(kwargs["image_data"]) == 2 * (1 + n)
        assert s["seed"] > 0 and s["max_tokens"] == 4096 and s["temperature"] == TEMP
        assert s["top_p"] == 0.95 and s["top_k"] == -1
        from vllm import SamplingParams

        effective = SamplingParams(
            temperature=s["temperature"],
            top_p=s["top_p"],
            top_k=s["top_k"],
            seed=s["seed"],
        )
        assert effective.temperature == TEMP and effective.top_p == (1.0 if TEMP == 0 else 0.95)
        text = ("Check the pose.\n</think>\n\n" if THINK else "") + (
            "```json\n" + json.dumps(CMD) + "\n```" if not n else "stop"
        )
        ids = self.t.encode(text, add_special_tokens=False) + [self.t.eos_token_id]
        return TokenOutput(
            token_ids=ids,
            log_probs=[-0.1] * len(ids),
            stop_reason="completed",
            num_preempted=0,
            extra_fields={},
        )
