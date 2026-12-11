# Copyright 2026 Google LLC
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

"""Deprecated alias of `tunix.deployment.launch.resolve_config`.

The code lives in `tunix.deployment.launch.resolve_config`. This name is kept so
that existing `tunix.dist_rl.launch.common.resolve_config` imports keep working.
New code should import `tunix.deployment.launch.resolve_config`.
"""

# TODO(noghabi): Remove this alias once MaxText imports
# `tunix.deployment.launch.resolve_config` instead of
# `tunix.dist_rl.launch.common.resolve_config`.

import sys

from tunix.deployment.launch import resolve_config as _resolve_config
from tunix.deployment.launch.resolve_config import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _resolve_config
