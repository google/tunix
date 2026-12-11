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

"""Deprecated alias of `tunix.rl.common.packing`.

The code lives in `tunix.rl.common.packing`. This name is kept so that existing
`tunix.rl.packing` imports keep working. New code should import
`tunix.rl.common.packing`.
"""

# TODO(noghabi): Remove this alias once MaxText imports
# `tunix.rl.common.packing` instead of `tunix.rl.packing`.

import sys

from tunix.rl.common import packing as _packing
from tunix.rl.common.packing import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _packing
