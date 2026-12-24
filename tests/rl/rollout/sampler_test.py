# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Sampler requests and responses in rollout/sampler.py."""

import asyncio
import importlib
import sys
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
import numpy as np

from tunix.rl.common import datatypes
from tunix.rl.rollout import sampler as base_sampler_lib


def _sample_response() -> base_sampler_lib.SamplingResponse:
  return base_sampler_lib.SamplingResponse(
      request_id="sample-req-1",
      text="Hello from Tunix sampler!",
      prompt_token_ids=np.array([1, 2], dtype=np.int32),
      token_ids=np.array([101, 102, 103], dtype=np.int32),
      logprobs=np.array([-0.1, -0.2, -0.05], dtype=np.float32),
      finish_reason="stop",
      routed_experts=np.zeros((1, 2, 3, 2), dtype=np.int32),
      metadata={"cached": True},
  )


def _sampling_request() -> base_sampler_lib.SamplingRequest:
  return base_sampler_lib.SamplingRequest(
      prompt="Solve 2+2",
      request_id="req-sample-42",
      max_tokens=64,
      route_key="traj_prompt_42_g0",
      stop=("</function>", "STOP"),
      temperature=0.25,
      top_p=0.9,
      metadata={"priority": "high"},
  )


def _weight_sync_request() -> base_sampler_lib.WeightSyncRequest:
  return base_sampler_lib.WeightSyncRequest(
      request_id="sync-req-1",
      controller_id="raiden-ctrl-0",
      policy_version=14,
      source_metadata={"mesh": "2x4"},
      extra_config={"timeout": 30.0},
      metadata={"trigger": "cron"},
  )


def _load_info() -> base_sampler_lib.LoadInfo:
  return base_sampler_lib.LoadInfo(
      request_id="load-req-1",
      num_requests_waiting=5,
      num_requests_running=2,
      kv_cache_usage_perc=0.45,
      metadata={"status": "ok"},
  )


class SamplerTest(parameterized.TestCase):

  def test_weight_sync_request_round_trips_through_cloudpickle(self):
    original = _weight_sync_request()
    restored = cloudpickle.loads(cloudpickle.dumps(original))

    self.assertEqual(restored.request_id, original.request_id)
    self.assertEqual(restored.controller_id, original.controller_id)
    self.assertEqual(restored.policy_version, original.policy_version)
    self.assertEqual(restored.source_metadata, original.source_metadata)
    self.assertEqual(restored.extra_config, original.extra_config)
    self.assertEqual(restored.metadata, original.metadata)

  def test_sampling_request_round_trips_through_cloudpickle(self):
    original = _sampling_request()
    restored = cloudpickle.loads(cloudpickle.dumps(original))

    self.assertEqual(restored.request_id, original.request_id)
    self.assertEqual(restored.prompt, original.prompt)
    self.assertEqual(restored.metadata, original.metadata)
    self.assertEqual(restored.max_tokens, original.max_tokens)
    self.assertEqual(restored.route_key, original.route_key)
    self.assertEqual(restored.stop, original.stop)
    self.assertEqual(restored.temperature, original.temperature)
    self.assertEqual(restored.top_p, original.top_p)

  def test_sampling_response_round_trips_through_cloudpickle(self):
    original = _sample_response()
    restored = cloudpickle.loads(cloudpickle.dumps(original))

    self.assertEqual(restored.request_id, original.request_id)
    self.assertEqual(restored.text, original.text)
    self.assertEqual(restored.finish_reason, original.finish_reason)
    self.assertEqual(restored.metadata, original.metadata)
    self.assertIsNone(restored.error)
    np.testing.assert_array_equal(restored.token_ids, original.token_ids)
    np.testing.assert_array_equal(
        restored.prompt_token_ids, original.prompt_token_ids
    )
    assert restored.logprobs is not None
    assert original.logprobs is not None
    np.testing.assert_allclose(restored.logprobs, original.logprobs)
    assert restored.routed_experts is not None
    assert original.routed_experts is not None
    np.testing.assert_array_equal(
        restored.routed_experts, original.routed_experts
    )

  def test_sampling_response_routed_experts(self):
    # Shape: [Batch, Layers, Length, Top K]
    routed_experts = np.arange(2 * 4 * 10 * 2, dtype=np.int32).reshape(
        (2, 4, 10, 2)
    )
    response = base_sampler_lib.SamplingResponse(
        routed_experts=routed_experts
    )
    assert response.routed_experts is not None
    self.assertEqual(response.routed_experts.shape, (2, 4, 10, 2))
    np.testing.assert_array_equal(response.routed_experts, routed_experts)

  def test_module_imports_without_ml_frameworks(self):
    orig = sys.modules["tunix.rl.rollout.sampler"]
    roots = (
        "jax",
        "flax",
        "optax",
        "torch",
        "jaxtyping",
        "vllm",
        "pathwaysutils",
        "tpu_sync",
    )
    prefixes = tuple(f"{r}." for r in roots)
    blocked = dict.fromkeys(
        (*roots, *(k for k in sys.modules if k.startswith(prefixes))),
        None,
    )
    try:
      with mock.patch.dict(sys.modules, blocked):
        sys.modules.pop("tunix.rl.rollout.sampler", None)
        reloaded = importlib.import_module("tunix.rl.rollout.sampler")
        self.assertIsNone(reloaded.SamplingResponse().routed_experts)
    finally:
      setattr(sys.modules["tunix.rl.rollout"], "sampler", orig)

  def test_sampling_response_enforces_shapes(self):
    with self.assertRaisesRegex(
        ValueError, "logprobs shape .* != token_ids shape"
    ):
      base_sampler_lib.SamplingResponse(
          token_ids=np.array([1, 2, 3]),
          logprobs=np.array([-0.1, -0.2]),
      )

  def test_load_info_defaults(self):
    load_info = base_sampler_lib.LoadInfo()
    self.assertEqual(load_info.num_requests_waiting, 0)
    self.assertEqual(load_info.num_requests_running, 0)
    self.assertEqual(load_info.kv_cache_usage_perc, 0.0)
    self.assertEqual(load_info.request_id, "")
    self.assertIsNone(load_info.error)
    self.assertEqual(load_info.metadata, {})

  def test_load_info_round_trips_through_cloudpickle(self):
    original = _load_info()
    restored = cloudpickle.loads(cloudpickle.dumps(original))

    self.assertEqual(restored.request_id, original.request_id)
    self.assertEqual(
        restored.num_requests_waiting, original.num_requests_waiting
    )
    self.assertEqual(
        restored.num_requests_running, original.num_requests_running
    )
    self.assertEqual(
        restored.kv_cache_usage_perc, original.kv_cache_usage_perc
    )
    self.assertEqual(restored.metadata, original.metadata)

  def test_sampling_request_optional_override_defaults(self):
    req = base_sampler_lib.SamplingRequest(prompt="hi")
    self.assertIsNone(req.stop)
    self.assertIsNone(req.temperature)
    self.assertIsNone(req.top_p)

  @parameterized.named_parameters(
      dict(
          testcase_name="all_none",
          stop=None,
          temperature=None,
          top_p=None,
          expected_stop=None,
          expected_temperature=None,
          expected_top_p=None,
      ),
      dict(
          testcase_name="empty_stop_tuple",
          stop=(),
          temperature=None,
          top_p=None,
          expected_stop=(),
          expected_temperature=None,
          expected_top_p=None,
      ),
      dict(
          testcase_name="multiple_stop_strings",
          stop=("</function>", "STOP"),
          temperature=None,
          top_p=None,
          expected_stop=("</function>", "STOP"),
          expected_temperature=None,
          expected_top_p=None,
      ),
      dict(
          testcase_name="int_zero_temperature_and_int_one_top_p",
          stop=None,
          temperature=0,
          top_p=1,
          expected_stop=None,
          expected_temperature=0.0,
          expected_top_p=1.0,
      ),
      dict(
          testcase_name="negative_zero_temperature_normalized",
          stop=None,
          temperature=-0.0,
          top_p=0.5,
          expected_stop=None,
          expected_temperature=0.0,
          expected_top_p=0.5,
      ),
      dict(
          testcase_name="numpy_scalar_coercion",
          stop=("END",),
          temperature=np.float32(0.5),
          top_p=np.float64(0.75),
          expected_stop=("END",),
          expected_temperature=0.5,
          expected_top_p=0.75,
      ),
      dict(
          testcase_name="numpy_int_temperature",
          stop=None,
          temperature=np.int64(2),
          top_p=None,
          expected_stop=None,
          expected_temperature=2.0,
          expected_top_p=None,
      ),
  )
  def test_sampling_request_valid_overrides(
      self,
      stop,
      temperature,
      top_p,
      expected_stop,
      expected_temperature,
      expected_top_p,
  ):
    req = base_sampler_lib.SamplingRequest(
        prompt="hi",
        stop=stop,
        temperature=temperature,
        top_p=top_p,
    )
    self.assertEqual(req.stop, expected_stop)
    self.assertEqual(req.temperature, expected_temperature)
    self.assertEqual(req.top_p, expected_top_p)

  @parameterized.named_parameters(
      dict(testcase_name="python_int", temperature=0, top_p=1),
      dict(
          testcase_name="numpy_float",
          temperature=np.float32(0.5),
          top_p=np.float64(0.75),
      ),
      dict(
          testcase_name="numpy_int",
          temperature=np.int64(2),
          top_p=np.int64(1),
      ),
  )
  def test_sampling_request_coerces_overrides_to_python_float(
      self, temperature, top_p
  ):
    req = base_sampler_lib.SamplingRequest(
        prompt="hi", temperature=temperature, top_p=top_p
    )
    self.assertIs(type(req.temperature), float)
    self.assertIs(type(req.top_p), float)

  @parameterized.named_parameters(
      dict(testcase_name="negative_zero_float", temperature=-0.0),
      dict(testcase_name="python_int_zero", temperature=0),
  )
  def test_sampling_request_normalizes_zero_temperature_sign(
      self, temperature
  ):
    req = base_sampler_lib.SamplingRequest(prompt="hi", temperature=temperature)
    # `repr` tells `0.0` apart from `-0.0`, which compare equal.
    self.assertEqual(repr(req.temperature), "0.0")

  @parameterized.named_parameters(
      dict(
          testcase_name="bare_str",
          bad_stop="END",
          exc_type=TypeError,
          regex="tuple of non-empty strings",
      ),
      dict(
          testcase_name="list_of_str",
          bad_stop=["END"],
          exc_type=TypeError,
          regex="tuple of non-empty strings",
      ),
      dict(
          testcase_name="set_of_str",
          bad_stop={"END"},
          exc_type=TypeError,
          regex="tuple of non-empty strings",
      ),
      dict(
          testcase_name="int_not_tuple",
          bad_stop=123,
          exc_type=TypeError,
          regex="tuple of non-empty strings",
      ),
      dict(
          testcase_name="int_element",
          bad_stop=("END", 42),
          exc_type=TypeError,
          regex=r"stop\[1\] must be a str",
      ),
      dict(
          testcase_name="none_element",
          bad_stop=(None,),
          exc_type=TypeError,
          regex=r"stop\[0\] must be a str",
      ),
      dict(
          testcase_name="bytes_element",
          bad_stop=(b"END",),
          exc_type=TypeError,
          regex=r"stop\[0\] must be a str",
      ),
      dict(
          testcase_name="empty_string_only",
          bad_stop=("",),
          exc_type=ValueError,
          regex=r"stop\[0\] must be a non-empty str",
      ),
      dict(
          testcase_name="empty_string_second",
          bad_stop=("END", ""),
          exc_type=ValueError,
          regex=r"stop\[1\] must be a non-empty str",
      ),
  )
  def test_sampling_request_rejects_invalid_stop(
      self, bad_stop, exc_type, regex
  ):
    with self.assertRaisesRegex(exc_type, regex):
      base_sampler_lib.SamplingRequest(prompt="hi", stop=bad_stop)

  @parameterized.named_parameters(
      dict(
          testcase_name="bool_true",
          bad_temp=True,
          exc_type=TypeError,
          regex="temperature must be a real number",
      ),
      dict(
          testcase_name="bool_false",
          bad_temp=False,
          exc_type=TypeError,
          regex="temperature must be a real number",
      ),
      dict(
          testcase_name="numpy_bool",
          bad_temp=np.bool_(True),
          exc_type=TypeError,
          regex="temperature must be a real number",
      ),
      dict(
          testcase_name="str_value",
          bad_temp="0.5",
          exc_type=TypeError,
          regex="temperature must be a real number",
      ),
      dict(
          testcase_name="negative",
          bad_temp=-0.01,
          exc_type=ValueError,
          regex="temperature must be >= 0.0",
      ),
      dict(
          testcase_name="nan",
          bad_temp=float("nan"),
          exc_type=ValueError,
          regex="temperature must be finite",
      ),
      dict(
          testcase_name="pos_inf",
          bad_temp=float("inf"),
          exc_type=ValueError,
          regex="temperature must be finite",
      ),
      dict(
          testcase_name="neg_inf",
          bad_temp=float("-inf"),
          exc_type=ValueError,
          regex="temperature must be finite",
      ),
      dict(
          testcase_name="numpy_nan",
          bad_temp=np.float32("nan"),
          exc_type=ValueError,
          regex="temperature must be finite",
      ),
  )
  def test_sampling_request_rejects_invalid_temperature(
      self, bad_temp, exc_type, regex
  ):
    with self.assertRaisesRegex(exc_type, regex):
      base_sampler_lib.SamplingRequest(prompt="hi", temperature=bad_temp)

  @parameterized.named_parameters(
      dict(
          testcase_name="bool_true",
          bad_top_p=True,
          exc_type=TypeError,
          regex="top_p must be a real number",
      ),
      dict(
          testcase_name="bool_false",
          bad_top_p=False,
          exc_type=TypeError,
          regex="top_p must be a real number",
      ),
      dict(
          testcase_name="numpy_bool",
          bad_top_p=np.bool_(False),
          exc_type=TypeError,
          regex="top_p must be a real number",
      ),
      dict(
          testcase_name="str_value",
          bad_top_p="0.9",
          exc_type=TypeError,
          regex="top_p must be a real number",
      ),
      dict(
          testcase_name="zero",
          bad_top_p=0.0,
          exc_type=ValueError,
          regex=r"top_p must be in \(0\.0, 1\.0\]",
      ),
      dict(
          testcase_name="negative",
          bad_top_p=-0.2,
          exc_type=ValueError,
          regex=r"top_p must be in \(0\.0, 1\.0\]",
      ),
      dict(
          testcase_name="above_one",
          bad_top_p=1.01,
          exc_type=ValueError,
          regex=r"top_p must be in \(0\.0, 1\.0\]",
      ),
      dict(
          testcase_name="nan",
          bad_top_p=float("nan"),
          exc_type=ValueError,
          regex="top_p must be finite",
      ),
      dict(
          testcase_name="pos_inf",
          bad_top_p=float("inf"),
          exc_type=ValueError,
          regex="top_p must be finite",
      ),
      dict(
          testcase_name="neg_inf",
          bad_top_p=float("-inf"),
          exc_type=ValueError,
          regex="top_p must be finite",
      ),
  )
  def test_sampling_request_rejects_invalid_top_p(
      self, bad_top_p, exc_type, regex
  ):
    with self.assertRaisesRegex(exc_type, regex):
      base_sampler_lib.SamplingRequest(prompt="hi", top_p=bad_top_p)

  def test_sampler_protocol_capability_defaults(self):
    class _MinimalSampler(base_sampler_lib.Sampler):

      def initialize(self) -> None:
        pass

      async def start(self, **kwargs):
        del kwargs

      async def stop(self, **kwargs):
        del kwargs

      async def pause(self, **kwargs):
        del kwargs

      async def resume(self, **kwargs):
        del kwargs

      async def get_mesh(self, **kwargs):
        del kwargs

      def routed_experts_shape(self) -> tuple[int, int] | None:
        return None

      async def sample(self, sampling_requests):
        del sampling_requests
        return base_sampler_lib.SamplingResponse()

      def get_target_state(self):
        return None

      async def get_weight_sync_metadata(self, **kwargs):
        del kwargs

      async def bind_weight_sync(self, sync_request=None, **kwargs):
        del sync_request, kwargs

      async def pre_weight_sync(self, sync_request, **kwargs):
        del sync_request, kwargs

      async def weight_sync(self, sync_request, **kwargs):
        del sync_request, kwargs

      async def post_weight_sync(self, sync_request, **kwargs):
        del sync_request, kwargs

      async def abort_weight_sync(self, sync_request, **kwargs):
        del sync_request, kwargs

      async def get_transfer_status(self, req_id, **kwargs):
        del req_id, kwargs
        return "SUCCESS"

      async def migrate_kv_cache(
          self, source_server_id, target_server_id, token_ids, **kwargs
      ) -> bool:
        del source_server_id, target_server_id, token_ids, kwargs
        return True

      async def get_load_info(self, **kwargs) -> base_sampler_lib.LoadInfo:
        del kwargs
        return base_sampler_lib.LoadInfo()

    sampler = _MinimalSampler()
    self.assertIsInstance(sampler, base_sampler_lib.Sampler)
    self.assertIs(sampler.supports_stop_strings, False)
    self.assertIs(sampler.supports_sampling_overrides, False)
    meta = asyncio.run(sampler.get_target_metadata())
    self.assertIsInstance(meta, datatypes.WeightSyncTargetMetadata)
    assert isinstance(meta, datatypes.WeightSyncTargetMetadata)
    self.assertIsNone(meta.state)
    self.assertIsNone(meta.hf_manifest)
    self.assertIsNone(meta.param_dtypes)
    self.assertIs(sampler.routed_experts_excludes_last_token, False)
    self.assertIsNone(asyncio.run(sampler.get_weight_mesh_shapes()))

  @parameterized.named_parameters(
      ("stop", "stop", None, None),
      ("length", "length", None, None),
      ("tool_calls", "tool_calls", None, None),
      ("abort", "abort", None, "finish_reason='abort'"),
      ("aborted_upper", " ABORTED ", None, "finish_reason=' ABORTED '"),
      ("canceled_us", "canceled", None, "finish_reason='canceled'"),
      ("cancelled_uk", "cancelled", None, "finish_reason='cancelled'"),
      ("error_finish_reason", "error", None, "finish_reason='error'"),
      (
          "error_info",
          "stop",
          datatypes.ErrorInfo(error_type="RuntimeError", message="boom"),
          "Sampler returned error (RuntimeError): boom",
      ),
  )
  def test_sampling_response_error_message(
      self,
      finish_reason: str,
      error: datatypes.ErrorInfo | None,
      expected_substr: str | None,
  ) -> None:
    resp = base_sampler_lib.SamplingResponse(
        request_id="req",
        text="",
        finish_reason=finish_reason,
        error=error,
    )
    msg = base_sampler_lib.sampling_response_error_message(resp)
    if expected_substr is None:
      self.assertIsNone(msg)
    else:
      self.assertIsNotNone(msg)
      assert msg is not None
      self.assertIn(expected_substr, msg)

  def test_sampling_response_error_message_rejects_non_str_finish_reason(
      self,
  ) -> None:
    resp = base_sampler_lib.SamplingResponse(
        request_id="req",
        text="",
        finish_reason=typing.cast(typing.Any, None),
    )
    with self.assertRaises(AttributeError):
      base_sampler_lib.sampling_response_error_message(resp)


if __name__ == "__main__":
  absltest.main()
