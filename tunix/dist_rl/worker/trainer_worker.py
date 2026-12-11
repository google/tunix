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

"""Deprecated alias of `tunix.rl.infra.worker.trainer_worker`.

The code lives in `tunix.rl.infra.worker.trainer_worker`. This name is kept so
that existing `tunix.dist_rl.worker.trainer_worker` imports keep working. New
code should import `tunix.rl.infra.worker.trainer_worker`.
"""

# TODO(noghabi): Remove this alias once MaxText imports
# `tunix.rl.infra.worker.trainer_worker` instead of
# `tunix.dist_rl.worker.trainer_worker`.

import sys

from tunix.rl.infra.worker import trainer_worker as _trainer_worker
from tunix.rl.infra.worker.trainer_worker import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _trainer_worker
