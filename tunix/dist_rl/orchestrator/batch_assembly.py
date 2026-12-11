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

"""Deprecated alias of `tunix.rl.infra.orchestrator.batch_assembly`.

The code lives in `tunix.rl.infra.orchestrator.batch_assembly`. This name is
kept so that existing `tunix.dist_rl.orchestrator.batch_assembly` imports keep
working. New code should import `tunix.rl.infra.orchestrator.batch_assembly`.
"""

# TODO(noghabi): Remove this alias once MaxText imports
# `tunix.rl.infra.orchestrator.batch_assembly` instead of
# `tunix.dist_rl.orchestrator.batch_assembly`.

import sys

from tunix.rl.infra.orchestrator import batch_assembly as _batch_assembly
from tunix.rl.infra.orchestrator.batch_assembly import *  # pylint: disable=wildcard-import,unused-wildcard-import

sys.modules[__name__] = _batch_assembly
