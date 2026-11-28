before run our project, you need first clone it to your local server.

```bash
git clone git@github.com:SEU-zxj/LLM-Augmented-MTR.git
```

# 1. Install

Install all the required packages

```bash
cd llm_augmented_prompt
pip install -r requirements.txt
```

# 2. Generate TC-Map

Before generate TC-Map, first make sure you have got **validation dataset** of [Waymo Open Motion Dataset (WOMD)](https://waymo.com/open/download/), you can refer to [Dataset Preparation](https://github.com/SEU-zxj/LLM-Augmented-MTR/blob/main/docs/model_docs/README.md#1-dataset-preparation).

Run file of TC-Map generation.

```bash
cd tc_map
python generate.py
```

# 3. Get Context from GPT4-V

Run file of context generation.

```bash
cd prompt
python result_quantify.py
```

Moreover, you can use `--bt` to define batch_tag, use `--bz` to define batch_size, use `--key` to define using which key in key_list, use `--on` to define output_name of output folder.

```bash
python result_quantify.py --bt 1 --bz 500 --key 1 --on test
```

# 4. Aggregate saved responses (offline)

Run these commands from the repository root. TC-map generation names samples
`<scenario_id>_<track_index>_<V|P|C>_<ground_truth_direction>.png`; the response
script keeps the same stem for its JSON file. The track index is the index in
`track_infos`, not an object ID or the red `0` drawn on the TC-map. The direction
suffix is copied as metadata only; it is never used to infer an LLM answer.

```bash
python llm_augmented_mtr/LLM_integrate/LLM_output/aggregate_responses.py \
  --input-dir llm_augmented_prompt/prompt/output/test \
  --output llm_augmented_mtr/LLM_integrate/LLM_output/raw_data/add_result_custom.json
```

This accepts saved OpenAI `choices[0].message.content` responses and extracted
objects with `Actions`, `Affordance`, and `Scenario_name`. Values may be
comma-separated strings or lists. JSON code fences and historical Python dict
literals are accepted without executing code. Unknown labels, truncated responses,
missing fields, malformed filenames and conflicting duplicate tracks fail with the
source filename. Identical duplicates are included once. An existing output is
preserved unless `--overwrite` is supplied; the full input is validated first.

Example output (two parallel entries for the same scenario):

```json
{
  "3d9982184d8af7c0": {
    "track_ids": [3, 11],
    "track_values": [["STRAIGHT"], ["LEFT-TURN"]],
    "track_affordances": [["SLOW-ALLOW"], ["LEFT-ALLOW"]],
    "track_scenarios": [["INTERSECTION"], ["INTERSECTION"]],
    "track_gts": ["STRAIGHT", "LEFT_TURN"]
  }
}
```

`track_values` holds the model's actions; `track_gts` is optional metadata for the
downstream converter. Output uses raw hyphenated labels so `format_convert.py`
can apply the repository's existing cleaning dictionaries.

Next, convert scenario aggregates to MTR info/context pickles:

```bash
python llm_augmented_mtr/LLM_integrate/LLM_output/format_convert.py \
  --raw-data-dir /path/to/aggregate_json_only \
  --validation-set-path /path/to/processed_scenarios_validation \
  --output-dir /path/to/converted_context
```

Use a dedicated aggregate directory to process only your new responses, or use
the default `raw_data` directory to include all released batches. The validation
path must refer to the WOMD split used to generate the TC-maps. The converter
creates `info_file/llm_used_dataset_info.pkl` and
`context_file/llm_output_context.pkl`. Embedding/retrieval and training remain the
separate steps in the [model tutorial](../model_docs/README.md#52-i-want-to-train-this-model-on-20-womd).
Aggregation does not recreate a historical checkpoint or reproduce Table III.

Offline regression tests (the downstream converter requires `tqdm`):

```bash
python -m unittest discover -s tests -v
```

# 5. Other Questions

If you have other questions regarding this repo, please create an issue, we will give feedback☺.


