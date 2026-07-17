# Copyright 2025 the LlamaFactory team.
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

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT.parent / "EmoLLM" / "datasets" / "multi_turn_dataset_2.json"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "emollm" / "emollm_sft.json"


def convert_example(example: Any, index: int) -> tuple[dict[str, Any], int]:
    if not isinstance(example, dict) or not isinstance(example.get("conversation"), list):
        raise ValueError(f"Example {index} must contain a conversation list.")

    conversation = example["conversation"]
    if not conversation:
        raise ValueError(f"Example {index} has an empty conversation.")

    messages = []
    system_prompts = set()
    for turn_index, turn in enumerate(conversation):
        if not isinstance(turn, dict):
            raise ValueError(f"Example {index}, turn {turn_index} must be an object.")

        user_content = turn.get("input")
        assistant_content = turn.get("output")
        if not isinstance(user_content, str) or not user_content.strip():
            raise ValueError(f"Example {index}, turn {turn_index} has an invalid input.")
        if not isinstance(assistant_content, str) or not assistant_content.strip():
            raise ValueError(f"Example {index}, turn {turn_index} has an invalid output.")

        system_prompt = turn.get("system", "")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError(f"Example {index}, turn {turn_index} has a non-string system prompt.")
        if system_prompt and system_prompt.strip():
            system_prompts.add(system_prompt.strip())

        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

    if len(system_prompts) > 1:
        raise ValueError(f"Example {index} contains conflicting system prompts.")

    return {"messages": messages, "system": next(iter(system_prompts), "")}, len(conversation)


def convert_dataset(source: Path) -> tuple[list[dict[str, Any]], int]:
    with source.open(encoding="utf-8") as input_file:
        source_data = json.load(input_file)

    if not isinstance(source_data, list):
        raise ValueError("The EmoLLM source file must contain a JSON array.")

    converted_data = []
    turn_count = 0
    for index, example in enumerate(source_data):
        converted_example, example_turn_count = convert_example(example, index)
        converted_data.append(converted_example)
        turn_count += example_turn_count

    return converted_data, turn_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert EmoLLM multi-turn data for LlamaFactory SFT.")
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Path to EmoLLM datasets/multi_turn_dataset_2.json.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output path for the converted dataset.")
    args = parser.parse_args()

    converted_data, turn_count = convert_dataset(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(converted_data, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    print(f"Converted {len(converted_data)} conversations / {turn_count} turns.")
    print(f"Source: {args.source}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
