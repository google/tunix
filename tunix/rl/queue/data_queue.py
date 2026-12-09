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

"""Deprecated alias of `tunix.rl.infra.queue.data_queue`.

The RL data queue lives in `tunix.rl.infra.queue.data_queue`. This name is kept
so that existing `tunix.rl.queue.data_queue` imports keep working. New code
should import `tunix.rl.infra.queue.data_queue`.
"""

# TODO(noghabi): Remove this alias once code outside Tunix imports
# `tunix.rl.infra.queue.data_queue` instead of `tunix.rl.queue.data_queue`.

import sys

from tunix.rl.infra.queue import data_queue as _data_queue
from tunix.rl.infra.queue.data_queue import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _data_queue
