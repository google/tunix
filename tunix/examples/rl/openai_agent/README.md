# OpenAI-Compatible Agent RL Example

This example demonstrates multi-turn RL training and standalone evaluation
serving against Tunix's in-process OpenAI `/v1/chat/completions` rollout
endpoint (`openai_server_config`).

Instead of implementing a Tunix-specific `BaseEnv` + `BaseAgent` loop, the
rollout worker starts a local OpenAI-compatible HTTP/SSE server and drives each
episode through an `AgentSessionRunner` (`ToolAgentSessionRunner` in
`openai_agent.py`) that streams multi-turn completions, executes a local
`calculate` tool, releases generation concurrency early via
`endpoint.end_generation()`, and grades the final `#### <integer>` answer.
Tunix records exact Token-In-Token-Out (TITO) token IDs, loss masks, and
rollout logprobs transparently on the server side.

## Quickstart (`RL_SESSION` Training)

Preview the resolved node commands without starting a job:

```bash
bash tunix/examples/rl/openai_agent/launcher.sh --dry-run
```

Launch distributed GRPO training on a single TPU host (trainer on chips 0-1,
rollout on chips 2-3 by default from `deployment/launch/base_dist_config.yaml`):

```bash
bash tunix/examples/rl/openai_agent/launcher.sh
```

Run held-out evaluation using the same `ToolAgentSessionRunner` without
starting a trainer:

```bash
bash tunix/examples/rl/openai_agent/launcher.sh run_mode=eval
```

Override runner settings or model/training parameters on the command line:

```bash
bash tunix/examples/rl/openai_agent/launcher.sh \
  agent_kwargs.max_tool_calls=4 \
  openai_server_config.max_turns=6 \
  rl_training_config.max_steps=50
```

## Standalone Serving (`STATELESS_EVAL`)

To serve an unrecorded OpenAI-compatible `/v1/chat/completions` endpoint from a
rollout node without an orchestrator or trainer:

*   **Local single host**:

    ```bash
    python -m tunix.deployment.runtime.main \
      --process_main=tunix.deployment.nodes.rollout.main \
      override_config_file=tunix/examples/rl/openai_agent/openai_agent.yaml \
      openai_server_config.mode=stateless_eval \
      openai_server_config.bind_port=8000 \
      weight_sync_config.mode=none
    ```

*   **GKE rollout deployment** (`launch.sh rollout`):

    ```bash
    bash tunix/examples/rl/openai_agent/launcher.sh rollout \
      cluster_config.target=k8s \
      cluster_config.k8s.tunix_image=<image> \
      openai_server_config.mode=stateless_eval \
      openai_server_config.bind_host=0.0.0.0 \
      openai_server_config.bind_port=8000 \
      weight_sync_config.mode=none
    ```

Any standard OpenAI client can then query the endpoint (pass an optional
`X-Tunix-Session-Id` header to keep sticky DP prefix-cache routing across turns
of the same conversation):

```python
import openai

client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="tunix-policy",
    messages=[{"role": "user", "content": "Compute (17 * 23) + 5."}],
    extra_headers={"X-Tunix-Session-Id": "eval-conv-1"},
)
print(resp.choices[0].message.content)
```

## Plugging In Your Own Agent Harness

To connect an external harness (such as `openai.AsyncOpenAI`, OpenHands, or
Harbor) in `RL_SESSION` mode:

1.  Implement `AgentSessionRunner` (`async def run(*, request, endpoint, episode_timeout_s, teardown_timeout_s) -> SessionOutcome`)
    and register it with `@session_runner.register_session_runner("my_runner")`.
2.  Point your harness's OpenAI client at `endpoint.base_url`, `endpoint.api_key`,
    and `endpoint.model`.
3.  Call `endpoint.end_generation()` immediately after the agent finishes
    calling the model and before running slow grading/verification.
4.  If the harness receives HTTP 400 after the session is sealed
    (`endpoint.get_terminal_reason()` is `MAX_CONTEXT_LIMIT_REACHED` or
    `MAX_STEPS_REACHED`), still run verification and return the resulting
    reward; report infrastructure or verifier failures as
    `RunnerExitReason.INFRA_ERROR` / `RunnerExitReason.VERIFIER_ERROR`.
5.  Pass `registry_module=<your.module>` and
    `openai_server_config.runner_name=my_runner` to `launcher.sh`.
