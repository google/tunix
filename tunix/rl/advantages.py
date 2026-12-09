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

"""Deprecated alias of `tunix.rl.algo.advantages`.

The RL advantage estimators live in `tunix.rl.algo.advantages`. This name is
kept so that existing `tunix.rl.advantages` imports keep working. New code
should import `tunix.rl.algo.advantages`.
"""

# TODO(noghabi): Remove this alias once code outside Tunix imports
# `tunix.rl.algo.advantages` instead of `tunix.rl.advantages`.

import sys

from tunix.rl.algo import advantages as _advantages
from tunix.rl.algo.advantages import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _advantages
