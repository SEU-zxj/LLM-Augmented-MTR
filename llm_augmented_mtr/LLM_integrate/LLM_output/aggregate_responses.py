"""Convert saved TC-map responses into the input format of format_convert.py.

No API calls, model weights, or WOMD downloads are required for this step.
"""
import argparse
import ast
import json
import re
from pathlib import Path

from data_cleaning_dict import (
    affordance_clean_dict, intention_clean_dict, scenario_clean_dict,
)

# map_utils.py uses the index into track_infos, NOT the Waymo object ID or
# the red '0' label drawn in the image. Underscores may occur in the GT suffix.
SAMPLE_NAME = re.compile(
    r"^(?P<scenario>[0-9a-fA-F]+)_(?P<track>[0-9]+)_[VPC]_(?P<gt>[A-Z_-]+)$"
)
FIELDS = (
    ("Actions", "track_values", intention_clean_dict),
    ("Affordance", "track_affordances", affordance_clean_dict),
    ("Scenario_name", "track_scenarios", scenario_clean_dict),
)


def parse_response(data):
    """Accept an OpenAI response envelope or the extracted response object."""
    if not isinstance(data, dict):
        raise ValueError("response must be a JSON object")
    if "choices" in data:
        choices = data["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("expected exactly one response choice")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("response choice must be an object")
        if choice.get("finish_reason") not in (None, "stop"):
            raise ValueError("response did not finish normally")
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("response is missing message content")
        data = message.get("content")
    if isinstance(data, str):
        text = data.strip()
        if text.startswith("```"):
            match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
            if not match:
                raise ValueError("invalid fenced response")
            text = match.group(1).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Historical result_quantify.py accepted Python dict literals.
            # literal_eval does not execute code; arbitrary expressions fail.
            try:
                data = ast.literal_eval(text)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("message content is not a JSON/dict literal") from exc
    if not isinstance(data, dict):
        raise ValueError("message content must describe an object")
    result = {}
    for source, target, mapping in FIELDS:
        value = data.get(source)
        if isinstance(value, str):
            value = [token.strip() for token in value.split(",")]
        if not isinstance(value, list) or not value:
            raise ValueError("{} must contain at least one label".format(source))
        labels = []
        for token in value:
            if not isinstance(token, str) or not token.strip():
                raise ValueError("{} contains an empty/non-string label".format(source))
            # Output the raw, hyphenated keys expected by format_convert.py.
            label = token.strip().upper().replace("_", "-")
            if label not in mapping:
                raise ValueError("unknown {} label: {!r}".format(source, token))
            labels.append(label)
        result[target] = labels
    return result


def aggregate_files(paths):
    """Validate the full batch before returning parallel, track-aligned arrays."""
    grouped = {}
    for path in sorted(map(Path, paths)):
        try:
            match = SAMPLE_NAME.fullmatch(path.stem)
            if not match:
                raise ValueError("expected <scenario>_<track_index>_<V|P|C>_<GT>.json")
            scenario = match.group("scenario")
            track = int(match.group("track"))
            gt = match.group("gt")
            if gt not in intention_clean_dict and gt.replace("_", "-") not in intention_clean_dict:
                raise ValueError("unknown ground-truth filename suffix: " + gt)
            record = parse_response(json.loads(path.read_text(encoding="utf-8")))
            record["track_gts"] = gt
            tracks = grouped.setdefault(scenario, {})
            if track in tracks and tracks[track] != record:
                raise ValueError("conflicting duplicate for scenario {} track {}".format(scenario, track))
            tracks[track] = record  # Identical copies do not duplicate a track.
        except (ValueError, OSError) as exc:
            raise ValueError("{}: {}".format(path, exc)) from exc
    if not grouped:
        raise ValueError("no response JSON files found")
    output = {}
    for scenario in sorted(grouped):
        tracks = grouped[scenario]
        entry = {"track_ids": sorted(tracks)}
        for key in ("track_values", "track_affordances", "track_scenarios", "track_gts"):
            entry[key] = [tracks[track][key] for track in entry["track_ids"]]
        output[scenario] = entry
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="directory containing per-TC-map JSON responses (searched recursively)")
    parser.add_argument("--output", required=True, type=Path,
                        help="aggregate JSON path, normally LLM_output/raw_data/add_result_<batch>.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        if not args.input_dir.is_dir():
            raise ValueError("input directory does not exist: " + str(args.input_dir))
        paths = [p for p in args.input_dir.rglob("*.json") if p.resolve() != args.output.resolve()]
        data = aggregate_files(paths)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w" if args.overwrite else "x", encoding="utf-8") as output:
            json.dump(data, output, indent=2, ensure_ascii=False)
            output.write("\n")
    except (ValueError, OSError) as exc:
        parser.exit(1, "error: {}\n".format(exc))
    print("Wrote {} scenarios / {} tracks to {}".format(
        len(data), sum(len(v["track_ids"]) for v in data.values()), args.output))


if __name__ == "__main__":
    main()
