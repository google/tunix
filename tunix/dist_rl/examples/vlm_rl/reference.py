# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch the original Miles VLM recipes from a fixed upstream checkout."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

MILES_REVISION = "aa39f1daaf6432b8dfc8c91d1db40d6b83ab7e59"
_RECIPES = {
    "geo3k": ("bash", "examples/geo3k_vlm/run_geo3k_vlm.sh"),
    "geo3k-token-space": (
        "python",
        "examples/geo3k_vlm/run_geo3k_qwen3_8_27b.py",
    ),
    "geo3k-multi": (
        "python",
        "examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn.py",
    ),
    "geo3k-multi-token-space": (
        "python",
        "examples/geo3k_vlm/multi_turn/run_geo3k_vlm_multi_turn_token_space.py",
    ),
    "timelens-prepare": ("python", "examples/timelens_video/prepare_data.py"),
    "timelens": ("python", "examples/timelens_video/run_timelens_qwen3_5.py"),
}


def command(recipe: str, extra_args: list[str]) -> list[str]:
  program, script = _RECIPES[recipe]
  if recipe == "geo3k" and extra_args:
    raise ValueError("Set MILES_SCRIPT_* environment variables for geo3k.")
  return [
      sys.executable if program == "python" else program,
      script,
      *extra_args,
  ]


def _verify_checkout(root: Path, script: str) -> None:
  def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

  if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
    raise ValueError(
        "--miles-root must point to the root of the Miles checkout."
    )
  if git("rev-parse", "HEAD") != MILES_REVISION:
    raise ValueError(f"Check out Miles revision {MILES_REVISION} first.")
  if git("status", "--porcelain", "--untracked-files=no"):
    raise ValueError("The Miles checkout has changes to tracked files.")
  if not (root / script).is_file():
    raise ValueError(f"Miles checkout does not contain {script}.")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--miles-root", type=Path, required=True)
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("recipe", choices=_RECIPES)
  parser.add_argument("extra_args", nargs=argparse.REMAINDER)
  args = parser.parse_args(argv)
  extra_args = args.extra_args
  if extra_args[:1] == ["--"]:
    extra_args = extra_args[1:]
  try:
    launch = command(args.recipe, extra_args)
    root = args.miles_root.resolve(strict=True)
    _verify_checkout(root, launch[1])
  except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))
  if args.dry_run:
    print(f"{root}: {shlex.join(launch)}")
    return 0
  # Miles launchers can stop existing Ray/SGLang processes. Run in the
  # dedicated Miles container described in the recipe README.
  os.chdir(root)
  os.execvp(launch[0], launch)
  return 0


if __name__ == "__main__":
  sys.exit(main())
