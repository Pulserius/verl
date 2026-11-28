# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import json
import logging
import os
from abc import ABC, abstractmethod
from hashlib import sha256
from time import perf_counter
from typing import Any

import hydra
import numpy as np
import ray
import torch
from cachetools import LRUCache
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel
from tensordict import TensorDict
from transformers import AutoTokenizer

from verl.protocol import DataProto
from verl.single_controller.ray.base import RayWorkerGroup
from verl.utils import hf_tokenizer
from verl.utils.async_routing import AsyncRoutingState
from verl.utils.fs import copy_to_local
from verl.utils.rollout_trace import RolloutTraceConfig, rollout_trace_attr, rollout_trace_op
from verl.workers.rollout.async_server import async_server_class

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

CONTROLLED_LENGTH_PROFILES = {
    "controlled_low": (224, 256, 288),
    "controlled_medium": (128, 256, 384),
    "controlled_high": (32, 256, 512),
}


class AsyncLLMServerManager:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: upstream least-request or predicted-outstanding-work routing
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(self, config: DictConfig, server_handles: list[ray.actor.ActorHandle], max_cache_size: int = 10000):
        """Initialize the AsyncLLMServerManager.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
            max_cache_size (int, optional): max cache size for request_id to server mapping. Defaults to 10000.
        """
        self.config = config
        self.server_handles = server_handles
        agent_config = config.actor_rollout_ref.rollout.agent
        self.routing_policy = agent_config.get("routing_policy", "least_requests")
        feedback_alpha = float(agent_config.get("routing_feedback_alpha", 0.2))
        self.routing_state = AsyncRoutingState(len(server_handles), self.routing_policy, feedback_alpha)

        # LRU cache to map request_id to server
        self.request_id_to_server = LRUCache(maxsize=max_cache_size)
        self._admission_condition = asyncio.Condition()
        self._admission_order = []
        self._admission_cursor = 0
        self._batch_started_at = 0.0
        self._route_records = []

    def begin_batch(self, request_specs: list[tuple[int, int, int]]) -> None:
        """Declare the deterministic first-turn admission order for one batch."""
        if any(server.active_requests for server in self.routing_state.servers):
            raise RuntimeError("Cannot begin an async rollout batch with active requests")
        if self._route_records:
            raise RuntimeError("Previous async route records were not consumed")
        if self.routing_policy == "predicted_work":
            request_specs = sorted(
                request_specs,
                key=lambda item: (-self.routing_state.estimate_base_seconds(item[1], item[2]), item[0]),
            )
        else:
            request_specs = sorted(request_specs)
        self._admission_order = [int(item[0]) for item in request_specs]
        self._admission_cursor = 0
        self._batch_started_at = perf_counter()

    async def _admit(
        self,
        request_id: str,
        request_index: int,
        prompt_tokens: int,
        response_budget: int,
    ):
        admission_started_at = perf_counter()
        sticky_server_index = self.request_id_to_server.get(request_id)
        if sticky_server_index is None:
            async with self._admission_condition:
                await self._admission_condition.wait_for(
                    lambda: self._admission_cursor < len(self._admission_order)
                    and self._admission_order[self._admission_cursor] == request_index
                )
                route_started_at = perf_counter()
                decision = self.routing_state.assign(prompt_tokens, response_budget)
                self.request_id_to_server[request_id] = decision.server_index
                self._admission_cursor += 1
                self._admission_condition.notify_all()
        else:
            route_started_at = perf_counter()
            decision = self.routing_state.assign(
                prompt_tokens,
                response_budget,
                sticky_server_index=int(sticky_server_index),
            )
        admitted_at = perf_counter()
        return decision, admitted_at - admission_started_at, admitted_at - route_started_at

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_index: int,
        response_budget: int,
    ) -> list[int]:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            List[int]: List of generated token ids.
        """
        decision, admission_wait_s, route_overhead_s = await self._admit(
            request_id,
            int(request_index),
            len(prompt_ids),
            int(response_budget),
        )
        server = self.server_handles[decision.server_index]
        dispatched_at = perf_counter()
        output = None
        success = False
        try:
            output = await server.generate.remote(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
            )
            success = True
            return output
        finally:
            finished_at = perf_counter()
            record = self.routing_state.complete(
                decision,
                elapsed_seconds=finished_at - dispatched_at,
                response_tokens=len(output) if output is not None else -1,
                success=success,
            )
            record.update(
                {
                    "policy": self.routing_policy,
                    "request_id": request_id,
                    "request_index": int(request_index),
                    "request_seed": int(sampling_params.get("seed", -1)),
                    "admission_wait_s": admission_wait_s,
                    "route_overhead_s": route_overhead_s,
                    "dispatch_offset_s": dispatched_at - self._batch_started_at,
                    "finish_offset_s": finished_at - self._batch_started_at,
                }
            )
            self._route_records.append(record)

    def finish_batch(self) -> dict[str, Any]:
        """Validate and return the completed request trace for one batch."""
        if self._admission_cursor != len(self._admission_order):
            raise RuntimeError("Not every async request reached the admission router")
        if any(server.active_requests for server in self.routing_state.servers):
            raise RuntimeError("Async rollout batch finished with active requests")
        records = sorted(self._route_records, key=lambda item: (item["request_index"], item["dispatch_offset_s"]))
        trace = {
            "policy": self.routing_policy,
            "admission_order": self._admission_order,
            "records": records,
            "server_state": self.routing_state.snapshot(),
        }
        self._route_records = []
        self._admission_order = []
        self._admission_cursor = 0
        return trace


class AgentLoopMetrics(BaseModel):
    """Agent loop performance metrics."""

    generate_sequences: float = 0.0
    tool_calls: float = 0.0


class AgentLoopOutput(BaseModel):
    """Agent loop output."""

    prompt_ids: list[int]
    """Prompt token ids."""
    response_ids: list[int]
    """Response token ids including LLM generated token, tool response token."""
    response_mask: list[int]
    """Response mask, 1 for LLM generated token, 0 for tool response token."""
    num_turns: int = 0
    """Number of chat turns, including user, assistant, tool."""
    metrics: AgentLoopMetrics
    """Auxiliary performance metrics"""
    request_id: str = ""
    """Deterministic logical request identity."""
    request_index: int = -1
    """Canonical position in the expanded trainer batch."""
    response_budget: int = 0
    """Requested maximum response tokens."""


# make hydra.utils.instantiate happy
class _DummyConfig:
    def __init__(self, config: DictConfig) -> None:
        self.config = config


class AgentLoopBase(ABC):
    """An agent loop takes a input message, chat with OpenAI compatible LLM server and interact with various
    environments."""

    _class_initialized = False

    def __init__(
        self, trainer_config: _DummyConfig, server_manager: AsyncLLMServerManager, tokenizer: AutoTokenizer, **kwargs
    ):
        """Initialize agent loop, each sample will have its own loop instance.

        Args:
            trainer_config (_DummyConfig): trainer config.
            server_manager (AsyncLLMServerManager): OpenAI compatible LLM server manager.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
        """
        self.init_class(trainer_config.config, tokenizer, **kwargs)
        self.config = trainer_config.config
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.loop = asyncio.get_running_loop()

    @classmethod
    def init_class(cls, config: DictConfig, tokenizer: AutoTokenizer, **kwargs):
        """This is used to do heavy initialization work that should shared across all instances. It's only called once.

        Args:
            config (DictConfig): trainer config.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
            **kwargs: extra kwargs from config file passed in by `hydra.utils.instantiate`.
        """
        if cls._class_initialized:
            return
        cls._class_initialized = True

    @abstractmethod
    async def run(self, messages: list[dict[str, Any]], sampling_params: dict[str, Any]) -> AgentLoopOutput:
        """Run agent loop to interact with LLM server and environment.

        Args:
            messages (List[Dict[str, Any]]): Input messages.
            sampling_params (Dict[str, Any]): LLM sampling params.

        Returns:
            AgentLoopOutput: Agent loop output.
        """
        raise NotImplementedError


"""Agent loop registry: key is agent_name, value is a dict of agent loop config
used by hydra.utils.instantiate to initialize agent loop instance.

https://hydra.cc/docs/advanced/instantiate_objects/overview/
"""
_agent_loop_registry: dict[str, dict] = {}


def register(agent_name: str):
    """Register agent loop class."""

    def decorator(subclass: type[AgentLoopBase]) -> type[AgentLoopBase]:
        fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
        _agent_loop_registry[agent_name] = {"_target_": fqdn}
        return subclass

    return decorator


@ray.remote
class AgentLoopWorker:
    """Agent loop worker takes a batch of messages and run each message in an agent loop."""

    def __init__(self, config: DictConfig, server_handles: list[ray.actor.ActorHandle]):
        """Initialize agent loop manager.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
        """
        self.config = config
        self.server_manager = AsyncLLMServerManager(config, server_handles)

        model_path = config.actor_rollout_ref.model.path
        self.model_name = "/".join(model_path.split("/")[-2:])
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=True)

        agent_loop_config_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        if agent_loop_config_path:
            agent_loop_configs = OmegaConf.load(agent_loop_config_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config

        trace_config = config.trainer.get("rollout_trace", {})
        trace_config = self.config.actor_rollout_ref.rollout.get("trace", {})
        RolloutTraceConfig.init(
            self.config.trainer.project_name,
            self.config.trainer.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
        )

    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """Generate sequences from agent loop.

        Args:
            batch (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
            - prompts: [bsz, prompt_length], prompt token ids from dataset.
            - responses: [bsz, response_length], output token ids include response tokens
              from LLM generation and observation tokens from tool_calls.
            - response_mask: [bsz, response_length], 1 for LLM generated tokens, 0 for observation/padding tokens.
            - input_ids: [bsz, prompt_length + response_length], whole sequence token ids, including prompt tokens
              and response tokens.
            - attention_mask: [bsz, prompt_length + response_length], 0 for padding tokens, 1 for other tokens.
            - position_ids: [bsz, prompt_length + response_length], incremental position ids.

            For multi-turn conversations:
            responses:     |<- LLM generation ->|<- tool_calls ->|<- LLM generation ->|<- padding ->|
            response_mask: | 1, 1, 1, ..., 1, 1 | 0, 0, .., 0, 0 | 1, 1, 1, ..., 1, 1 | 0, 0, ..., 0|
        """
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            repetition_penalty=1.0,
        )

        # override sampling params for validation
        if batch.meta_info.get("validate", False):
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["temperature"] = config.val_kwargs.temperature

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch.non_tensor_batch:
            batch.non_tensor_batch["agent_name"] = np.array(["single_turn_agent"] * len(batch), dtype=object)

        tasks = []
        agent_names = batch.non_tensor_batch["agent_name"]
        raw_prompts = batch.non_tensor_batch["raw_prompt"]
        request_ids = batch.non_tensor_batch["async_request_id"]
        request_indices = batch.non_tensor_batch["async_request_index"]
        request_seeds = batch.non_tensor_batch["async_request_seed"]
        prompt_lengths = batch.batch["attention_mask"].sum(dim=-1).tolist()
        length_profile = config.get("length_profile", "natural")
        if length_profile not in {"natural", *CONTROLLED_LENGTH_PROFILES}:
            raise ValueError(f"Unknown rollout length profile: {length_profile}")
        controlled = length_profile != "natural"
        if controlled:
            profile = CONTROLLED_LENGTH_PROFILES[length_profile]
            if max(profile) > config.response_length:
                raise ValueError(f"Length profile {length_profile} requires response length {max(profile)}")
            response_budgets = [profile[(int(length) // 16) % len(profile)] for length in prompt_lengths]
        else:
            response_budgets = [int(config.response_length)] * len(batch)
        self.server_manager.begin_batch(
            [
                (int(request_index), int(prompt_length), int(response_budget))
                for request_index, prompt_length, response_budget in zip(
                    request_indices, prompt_lengths, response_budgets, strict=True
                )
            ]
        )
        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(raw_prompts))

        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1), index, batch.meta_info.get("validate", False)
        )

        for agent_name, messages, trajectory, request_id, request_index, request_seed, response_budget in zip(
            agent_names,
            raw_prompts,
            trajectory_info,
            request_ids,
            request_indices,
            request_seeds,
            response_budgets,
            strict=True,
        ):
            tasks.append(
                asyncio.create_task(
                    self._run_agent_loop(
                        agent_name,
                        messages.tolist(),
                        sampling_params,
                        trajectory,
                        str(request_id),
                        int(request_index),
                        int(request_seed),
                        int(response_budget),
                        controlled,
                    )
                )
            )
        outputs = await asyncio.gather(*tasks)

        output = self._postprocess(outputs)
        output.meta_info["async_route_trace"] = self.server_manager.finish_batch()
        return output

    async def _run_agent_loop(
        self,
        agent_name: str,
        messages: list[dict[str, Any]],
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        request_id: str,
        request_index: int,
        request_seed: int,
        response_budget: int,
        controlled: bool,
    ) -> AgentLoopOutput:
        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=_DummyConfig(config=self.config),
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
            )
            agent_loop.request_id = request_id
            agent_loop.request_index = request_index
            agent_loop.response_budget = response_budget
            request_sampling_params = dict(sampling_params)
            request_sampling_params.update(
                seed=request_seed,
                max_tokens=response_budget,
                ignore_eos=controlled,
            )
            output = await agent_loop.run(messages, request_sampling_params)
            output.request_id = request_id
            output.request_index = request_index
            output.response_budget = response_budget
            return output

    def _postprocess(self, inputs: list[AgentLoopOutput]) -> DataProto:
        # NOTE: consistent with batch version of generate_sequences in vllm_rollout_spmd.py
        # prompts: left pad
        # responses: right pad
        # input_ids: prompt + response
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]

        # prompts
        self.tokenizer.padding_side = "left"
        outputs = self.tokenizer.pad(
            [{"input_ids": input.prompt_ids} for input in inputs],
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.prompt_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        prompt_ids, prompt_attention_mask = outputs["input_ids"], outputs["attention_mask"]

        # responses
        self.tokenizer.padding_side = "right"
        outputs = self.tokenizer.pad(
            [{"input_ids": input.response_ids} for input in inputs],
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        response_ids, response_attention_mask = outputs["input_ids"], outputs["attention_mask"]

        # response_mask
        outputs = self.tokenizer.pad(
            [{"input_ids": input.response_mask} for input in inputs],
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        response_mask = outputs["input_ids"]
        assert response_ids.shape == response_mask.shape, (
            f"mismatch in response_ids and response_mask shape: {response_ids.shape} vs {response_mask.shape}"
        )
        response_mask = response_mask * response_attention_mask

        input_ids = torch.cat([prompt_ids, response_ids], dim=1)
        attention_mask = torch.cat([prompt_attention_mask, response_attention_mask], dim=1)
        position_ids = (attention_mask.cumsum(dim=1) - 1) * attention_mask

        batch = TensorDict(
            {
                "prompts": prompt_ids,  # [bsz, prompt_length]
                "responses": response_ids,  # [bsz, response_length]
                "response_mask": response_mask,  # [bsz, response_length]
                "input_ids": input_ids,  # [bsz, prompt_length + response_length]
                "attention_mask": attention_mask,  # [bsz, prompt_length + response_length]
                "position_ids": position_ids,  # [bsz, prompt_length + response_length]
            },
            batch_size=len(input_ids),
        )

        num_turns = np.array([input.num_turns for input in inputs], dtype=np.int32)
        metrics = [input.metrics.model_dump() for input in inputs]
        request_ids = np.array([input.request_id for input in inputs], dtype=object)
        request_indices = np.array([input.request_index for input in inputs], dtype=object)
        response_budgets = np.array([input.response_budget for input in inputs], dtype=object)
        return DataProto(
            batch=batch,
            non_tensor_batch={
                "__num_turns__": num_turns,
                "async_request_id": request_ids,
                "async_request_index": request_indices,
                "async_response_budget": response_budgets,
            },
            meta_info={"metrics": metrics},
        )


async def get_trajectory_info(step, index, validate):
    """Get trajectory info.

    Args:
        step (int): global steps in the trainer.
        index (list): form datastore extra_info.index column.
        validate (bool): whether is a validate step.

    Returns:
        list: trajectory.
    """
    trajectory_info = []
    rollout_n = 0
    for i in range(len(index)):
        if i > 0 and index[i - 1] == index[i]:
            rollout_n += 1
        else:
            rollout_n = 0
        trajectory_info.append({"step": step, "sample_index": index[i], "rollout_n": rollout_n, "validate": validate})
    return trajectory_info


class AgentLoopManager:
    """Agent loop manager that manages a group of agent loop workers."""

    def __init__(self, config: DictConfig, worker_group: RayWorkerGroup):
        """Initialize agent loop manager.

        Args:
            config (DictConfig): trainer config.
            worker_group (RayWorkerGroup): ActorRolloutRef worker group.
        """
        self.config = config
        self.worker_group = worker_group

        self._initialize_llm_servers()
        self._init_agent_loop_workers()

        # Initially we're in sleep mode.
        self.sleep()

    def _initialize_llm_servers(self):
        self.rollout_tp_size = self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        self.rollout_dp_size = self.worker_group.world_size // self.rollout_tp_size

        register_center = ray.get_actor(f"{self.worker_group.name_prefix}_register_center")
        workers_info = ray.get(register_center.get_worker_info.remote())
        assert len(workers_info) == self.worker_group.world_size

        self.async_llm_servers = [None] * self.rollout_dp_size
        self.server_addresses = [None] * self.rollout_dp_size

        if self.config.actor_rollout_ref.rollout.agent.custom_async_server:
            server_class = async_server_class(
                rollout_backend=self.config.actor_rollout_ref.rollout.name,
                rollout_backend_module=self.config.actor_rollout_ref.rollout.agent.custom_async_server.path,
                rollout_backend_class=self.config.actor_rollout_ref.rollout.agent.custom_async_server.name,
            )
        else:
            server_class = async_server_class(rollout_backend=self.config.actor_rollout_ref.rollout.name)

        # Start all server instances, restart if address already in use.
        unready_dp_ranks = set(range(self.rollout_dp_size))
        while len(unready_dp_ranks) > 0:
            servers = {
                rollout_dp_rank: server_class.options(
                    # make sure AsyncvLLMServer colocates with its corresponding workers
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=workers_info[rollout_dp_rank * self.rollout_tp_size],
                        soft=False,
                    ),
                    name=f"async_llm_server_{rollout_dp_rank}",
                ).remote(self.config, self.rollout_dp_size, rollout_dp_rank, self.worker_group.name_prefix)
                for rollout_dp_rank in unready_dp_ranks
            }

            for rollout_dp_rank, server in servers.items():
                try:
                    address = ray.get(server.get_server_address.remote())
                    self.server_addresses[rollout_dp_rank] = address
                    self.async_llm_servers[rollout_dp_rank] = server
                    unready_dp_ranks.remove(rollout_dp_rank)
                except Exception:
                    ray.kill(server)
                    print(f"rollout server {rollout_dp_rank} failed, maybe address already in use, restarting...")

        # All server instances are ready, init AsyncLLM engine.
        ray.get([server.init_engine.remote() for server in self.async_llm_servers])

    def _init_agent_loop_workers(self):
        self.agent_loop_workers = []
        for i in range(self.config.actor_rollout_ref.rollout.agent.num_workers):
            self.agent_loop_workers.append(
                AgentLoopWorker.options(
                    name=f"agent_loop_worker_{i}",
                ).remote(self.config, self.async_llm_servers)
            )

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Split input batch and dispatch to agent loop workers.

        Args:
            prompts (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
        """
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.wake_up()
        request_count = len(prompts)
        step = int(prompts.meta_info.get("global_steps", -1))
        validate = bool(prompts.meta_info.get("validate", False))
        base_seed = int(self.config.actor_rollout_ref.rollout.get("seed", 0))
        seed_step = max(step, 0)
        rng = np.random.default_rng([base_seed, seed_step, int(validate)])
        request_seeds = rng.integers(0, 2**31 - 1, size=request_count, dtype=np.int64)
        dataset_indices = prompts.non_tensor_batch.get("index", np.arange(request_count))
        request_ids = np.array(
            [
                f"{'val' if validate else 'train'}:{step}:{position}:{dataset_index}"
                for position, dataset_index in enumerate(dataset_indices)
            ],
            dtype=object,
        )
        prompts.non_tensor_batch["async_request_id"] = request_ids
        prompts.non_tensor_batch["async_request_index"] = np.arange(request_count, dtype=object)
        prompts.non_tensor_batch["async_request_seed"] = request_seeds.astype(object)
        chunkes = prompts.chunk(len(self.agent_loop_workers))
        outputs = ray.get(
            [
                worker.generate_sequences.remote(chunk)
                for worker, chunk in zip(self.agent_loop_workers, chunkes, strict=True)
            ]
        )
        route_traces = [chunk.meta_info.pop("async_route_trace") for chunk in outputs]
        output = DataProto.concat(outputs)
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.sleep()

        returned_indices = output.non_tensor_batch["async_request_index"].astype(np.int64)
        if not np.array_equal(returned_indices, np.arange(request_count)):
            raise RuntimeError("Async rollout outputs did not preserve canonical request order")
        if not torch.equal(output.batch["prompts"].cpu(), prompts.batch["input_ids"].cpu()):
            raise RuntimeError("Async rollout outputs did not match the original prompt order")
        responses = output.batch["responses"]
        response_lengths = output.batch["attention_mask"][:, -responses.shape[1] :].sum(dim=-1).tolist()
        route_record = {
            "policy": self.config.actor_rollout_ref.rollout.agent.get("routing_policy", "least_requests"),
            "step": step,
            "validate": validate,
            "request_count": request_count,
            "prompt_sha256": sha256(prompts.batch["input_ids"].cpu().numpy().tobytes()).hexdigest(),
            "response_sha256": sha256(responses.cpu().numpy().tobytes()).hexdigest(),
            "request_ids": request_ids.tolist(),
            "request_seeds": request_seeds.tolist(),
            "response_budgets": output.non_tensor_batch["async_response_budget"].astype(int).tolist(),
            "response_lengths": [int(length) for length in response_lengths],
            "worker_traces": route_traces,
        }
        print("async_rollout_benchmark " + json.dumps(route_record, sort_keys=True), flush=True)

        # calculate performance metrics
        metrics = [output.meta_info["metrics"] for output in outputs]  # List[List[Dict[str, str]]]
        timing = self._performance_metrics(metrics, output)

        output.meta_info = {"timing": timing}
        return output

    def _performance_metrics(self, metrics: list[list[dict[str, str]]], output: DataProto) -> dict[str, float]:
        timing = {}
        t_generate_sequences = np.array([metric["generate_sequences"] for chunk in metrics for metric in chunk])
        t_tool_calls = np.array([metric["tool_calls"] for chunk in metrics for metric in chunk])
        timing["agent_loop/generate_sequences/min"] = t_generate_sequences.min()
        timing["agent_loop/generate_sequences/max"] = t_generate_sequences.max()
        timing["agent_loop/generate_sequences/mean"] = t_generate_sequences.mean()
        timing["agent_loop/tool_calls/min"] = t_tool_calls.min()
        timing["agent_loop/tool_calls/max"] = t_tool_calls.max()
        timing["agent_loop/tool_calls/mean"] = t_tool_calls.mean()

        # batch sequence generation is bounded by the slowest sample
        slowest = np.argmax(t_generate_sequences + t_tool_calls)
        attention_mask = output.batch["attention_mask"][slowest]
        prompt_length = output.batch["prompts"].shape[1]
        timing["agent_loop/slowest/generate_sequences"] = t_generate_sequences[slowest]
        timing["agent_loop/slowest/tool_calls"] = t_tool_calls[slowest]
        timing["agent_loop/slowest/prompt_length"] = attention_mask[:prompt_length].sum().item()
        timing["agent_loop/slowest/response_length"] = attention_mask[prompt_length:].sum().item()

        return timing

    def wake_up(self):
        """Wake up all rollout server instances."""
        ray.get([server.wake_up.remote() for server in self.async_llm_servers])

    def sleep(self):
        """Sleep all rollout server instances."""
        ray.get([server.sleep.remote() for server in self.async_llm_servers])
