# Copyright 2025 Google LLC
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

"""Deprecated alias of `tunix.utils.reshard`.

Resharding is not specific to RL, so the module lives in `tunix.utils.reshard`.
This name is kept so that existing `tunix.rl.reshard` imports keep working. New
code should import `tunix.utils.reshard`.
"""

# TODO(noghabi): Remove this alias once code outside Tunix imports
# `tunix.utils.reshard` instead of `tunix.rl.reshard`.

import sys

from tunix.utils import reshard as _reshard
from tunix.utils.reshard import *  # pylint: disable=wildcard-import,unused-wildcard-import

# Make this name the same module object as `tunix.utils.reshard`. The wildcard
# import above only tells static checkers which public names exist; without
# this, private names would be missing here and `mock.patch` on a
# `tunix.rl.reshard` attribute would patch a copy that the real module never
# reads.
sys.modules[__name__] = _reshard
