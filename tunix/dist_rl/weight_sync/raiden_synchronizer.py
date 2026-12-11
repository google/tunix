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

"""Deprecated alias of `tunix.rl.weight_sync.raiden_synchronizer`.

The code lives in `tunix.rl.weight_sync.raiden_synchronizer`. This name is kept
so that existing `tunix.dist_rl.weight_sync.raiden_synchronizer` imports keep
working. New code should import `tunix.rl.weight_sync.raiden_synchronizer`.
"""

# TODO(noghabi): Remove this alias once MaxText imports
# `tunix.rl.weight_sync.raiden_synchronizer` instead of
# `tunix.dist_rl.weight_sync.raiden_synchronizer`.

import sys

from tunix.rl.weight_sync import raiden_synchronizer as _raiden_synchronizer
from tunix.rl.weight_sync.raiden_synchronizer import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _raiden_synchronizer
