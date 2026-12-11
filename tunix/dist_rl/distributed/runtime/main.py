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

"""Deprecated alias of `tunix.deployment.runtime.main`.

The code lives in `tunix.deployment.runtime.main`. This name is kept so that
existing `tunix.dist_rl.distributed.runtime.main` imports and
`python -m tunix.dist_rl.distributed.runtime.main` launches keep working. New
code should use `tunix.deployment.runtime.main`.
"""

# TODO(noghabi): Remove this alias once MaxText launches
# `tunix.deployment.runtime.main` instead of
# `tunix.dist_rl.distributed.runtime.main`.

import sys

from tunix.deployment.runtime import main as _main
from tunix.deployment.runtime.main import *  # pylint: disable=wildcard-import,unused-wildcard-import

if __name__ == "__main__":
  # `python -m tunix.dist_rl.distributed.runtime.main ...` runs this file as
  # `__main__`; run the new module's entry point instead of only aliasing it.
  _main.main(sys.argv)
else:
  sys.modules[__name__] = _main
