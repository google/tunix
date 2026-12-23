# Distributed On-Policy Distillation (OPD)

Sampled-token on-policy distillation trains a student on its own rollouts
against a frozen teacher. A teacher served by vLLM
(`opd_config.teacher_engine: "vllm"`) scores every token the student sampled,
and the per-token advantage becomes

```
task_reward_coefficient * A_grpo - coefficient * (logp_student - logp_teacher)
```

which the existing GRPO loss, batch assembly, trainer, and weight sync train on.
`opd_config` in `deployment/launch/base_dist_config.yaml` documents every
setting; OPD requires unfiltered temperature-1 sampling, rollout logprobs,
strictly on-policy training, and Raiden weight sync.

`launcher.sh` distills Qwen3-8B into Qwen3-0.6B on GSM8K (pure OPD, no task
reward) with `opd_gsm8k.yaml` on top of
`deployment/launch/base_dist_config.yaml`. The GSM8K task module (data,
environment, agent) comes from `../math_gsm8k`.

1.  Serve the frozen teacher on its own host with vLLM (keeping the default
    `--logprobs-mode raw_logprobs`), for example on 4 TPU chips:

    ```bash
    vllm serve Qwen/Qwen3-8B \
      --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 8192 \
      --host 0.0.0.0 --port 8000
    ```

2.  Train the student on an 8-chip TPU host (trainer on chips 0-3, rollout on
    chips 4-7):

    ```bash
    bash tunix/examples/rl/opd/launcher.sh \
      opd_config.teacher_urls.default=http://teacher-host:8000
    ```

Change settings in `opd_gsm8k.yaml` or with `section.key=value` arguments;
`--dry-run` prints the node commands without starting them. For hybrid OPD +
GRPO, set `opd_config.task_reward_coefficient` above 0.

## GKE

`k8s_launcher.sh` runs the same recipe on GKE TPU v5p with one single-host
`2x2x1` slice each for the teacher, the trainer, and the rollout. Deploy the
teacher in the run's namespace first (`k8s_teacher.yaml` defines the Service
`opd-teacher`, the launcher's `opd_config.teacher_urls.default`), wait until the
`opd-teacher` pod is Ready, then start the run:

```bash
kubectl apply -n <namespace> -f tunix/examples/rl/opd/k8s_teacher.yaml
bash tunix/examples/rl/opd/k8s_launcher.sh \
  cluster_config.k8s.namespace=<namespace> \
  cluster_config.k8s.tunix_image=<image>
```

To delete the run and then the teacher:

```bash
bash tunix/examples/rl/opd/k8s_launcher.sh stop \
  cluster_config.k8s.namespace=<namespace>
kubectl delete -n <namespace> -f tunix/examples/rl/opd/k8s_teacher.yaml
```
