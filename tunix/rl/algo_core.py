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

"""Deprecated alias of `tunix.rl.algo.algo_core`.

RL algorithm core functions live in `tunix.rl.algo.algo_core`. This name is
kept so that existing `tunix.rl.algo_core` imports keep working. New code
should import `tunix.rl.algo.algo_core`.
"""

# TODO(noghabi): Remove this alias once code outside Tunix imports
# `tunix.rl.algo.algo_core` instead of `tunix.rl.algo_core`.

import sys

from tunix.rl.algo import algo_core as _algo_core
from tunix.rl.algo.algo_core import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _algo_core
