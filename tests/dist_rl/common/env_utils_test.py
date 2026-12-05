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

"""Unit tests for distributed RL environment variable parsing utilities."""

import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from tunix.dist_rl.common import env_utils


class EnvUtilsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("unset_false", {}, False, False),
      ("unset_true", {}, True, True),
      ("blank_uses_default", {"FLAG": "  "}, True, True),
      ("truthy_one", {"FLAG": "1"}, False, True),
      ("truthy_true_padded", {"FLAG": " TRUE "}, False, True),
      ("truthy_yes", {"FLAG": "YeS"}, False, True),
      ("falsy_zero", {"FLAG": "0"}, True, False),
      ("falsy_no", {"FLAG": "no"}, True, False),
  )
  def test_parse_env_bool(
      self, env: dict[str, str], default: bool, expected: bool
  ):
    with mock.patch.dict(os.environ, env, clear=True):
      self.assertEqual(
          env_utils.parse_env_bool("FLAG", default=default, strict=True),
          expected,
      )

  def test_parse_env_bool_strict_rejects_invalid_token(self):
    with mock.patch.dict(os.environ, {"FLAG": "maybe"}, clear=True):
      self.assertFalse(env_utils.parse_env_bool("FLAG", strict=False))
      with self.assertRaisesRegex(ValueError, "Unsupported FLAG='maybe'"):
        env_utils.parse_env_bool("FLAG", strict=True)

  @parameterized.named_parameters(
      ("bare_token", "TOKEN", True),
      ("bare_secret", "SECRET", True),
      ("bare_password", "PASSWORD", True),
      ("bare_credential", "CREDENTIAL", True),
      ("bare_credentials", "CREDENTIALS", True),
      ("bare_key", "KEY", True),
      ("bare_api_key", "API_KEY", True),
      ("prefixed_token", "HF_TOKEN", True),
      ("mixed_case_api_key", "VLLM_api_key", True),
      ("lowercase_token", "my_api_token", True),
      ("prefixed_secret", "CUSTOM_SECRET", True),
      ("prefixed_password", "DB_PASSWORD", True),
      ("prefixed_credential", "MY_CREDENTIAL", True),
      ("prefixed_credentials", "DB_CREDENTIALS", True),
      ("access_key", "AWS_SECRET_ACCESS_KEY", True),
      ("auth_key", "SERVICE_AUTH_KEY", True),
      ("encryption_key", "VLLM_ENCRYPTION_KEY", True),
      ("kaggle_key", "KAGGLE_KEY", True),
      ("private_key", "SSH_PRIVATE_KEY", True),
      ("secret_key", "SECRET_KEY", True),
      ("session_key", "SANDBOX_SESSION_KEY", True),
      ("signing_key", "SIGNING_KEY", True),
      ("gcp_key_file_path", "GOOGLE_APPLICATION_CREDENTIALS", False),
      ("gcp_key_file_path_lower", "google_application_credentials", False),
      ("node_selector_key", "NODE_SELECTOR_KEY", False),
      ("node_selector_key_lower", "node_selector_key", False),
      ("non_credential_entity", "WANDB_ENTITY", False),
      ("non_credential_home", "HF_HOME", False),
      ("non_credential_vllm", "VLLM_LOGGING_LEVEL", False),
  )
  def test_is_credential_env_var(self, name: str, expected: bool):
    self.assertEqual(env_utils.is_credential_env_var(name), expected)


if __name__ == "__main__":
  absltest.main()
