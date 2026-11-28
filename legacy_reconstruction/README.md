# Legacy reconstruction — experimental, not a verified evaluation release

The released epoch-29 checkpoint has 898 model-state tensors. Its additional hint
parameters are a 4→512 linear layer and three Transformer decoder layers
(512 hidden dimensions, 1024 feed-forward dimensions).

`hint_candidate.py` restores this parameter layout. Its original four-number
codebook is transcribed from the author's [Feb 19–25 notes](https://app.notion.com/p/7a7625c668564f39bbfaa42e894401c1).
The ordered-intent weights n..1, normalized by their sum, are documented in the
[Feb 17–18 notes](https://app.notion.com/p/e4535d11cfed4a918e23ae18e584303d).
It does not use future ground truth to construct inference hints.

## What has been checked

- The actual archived checkpoint loads all 56 hint-block tensors with strict=True.
- A CPU hint-block forward with explicit input/query tensors is finite, repeatable
  in eval mode, and changes when the hint changes.
- A constructor-only check of the public MTR backbone plus the legacy parameter
  modules strictly loads all 898 tensors without missing/unexpected keys.
- Ten offline tests pass on debug, including codebook weighting and malformed
  input rejection.

## What has NOT been recovered or tested

The historical hint attention-head count, activation, normalization order/epsilon,
query initialization, placement within MTR, and token repetition/shape semantics
are not uniquely established by tensor shapes. The candidate's required options
record these assumptions explicitly. Do not call this the recovered original
forward or use it to claim reproduction of Table III.

The four-number codebook is a stronger reconstruction source than guessing from
weights, but the original retrieval outputs/validation subset and complete legacy
input pipeline have not been recovered. No full-model forward, GPU kernel,
WOMD evaluation or training has been run.

`verify_parameter_layout.py` is **only a CPU parameter-construction check**. It
uses isolated unavailable-extension placeholders and temporarily suppresses the
constructor's CUDA transfer; it does not replace CUDA operators for inference.
Never use that path as a model-evaluation command. The original model configs are not switched to this candidate. A separate
experimental config is documented below.

The experimental command below is for testing the reconstruction assumptions,
not a historical reproduction claim. The MTR metric implementation can stay the same while evaluated
sample lists differ; both must be recorded independently.

## Experimental full-model integration (compat/legacy-epoch29 branch only)

The separate `LegacyIntentionMTRDecoder` is now registered in the model factory.
The normal `MTRDecoder` remains the default in all original configs. The legacy
config explicitly selects the candidate and records its forward assumptions.
Legacy checkpoints are loaded strictly; missing/extra keys or incompatible tensor
shapes fail instead of leaving randomly initialized context weights.

The adapter reuses the public `context_data_encoder_20.pkl` files. It selects the
first retrieved intent list, normalizes its rank weights and maps the eight
intent channels through the recovered 4D codebook. Affordance/scenario channels
are not used by this old checkpoint. This is a replacement data path; it does not
recover the original `valid_standardAngle_all_types_map_align_GPT.pkl` or its
5,864-scenario subset. Missing or invalid hints fail rather than reading future GT.

The full forward candidate uses zero initial query content, repeats the projected
hint memory over 64 queries and applies the 3-layer hint decoder once before the
main motion-decoder loop. These are explicit reconstruction choices. They have
not been confirmed as the exact historical computation, and the branch does not
claim reproduction of Table III.

### Command for a user who already has WOMD/context files and compiled MTR ops

Set `DATA_CONFIG.DATA_ROOT` in the legacy YAML to your processed WOMD directory.
Place the existing context files as in the normal model tutorial, including
`llm_augmented_mtr/LLM_integrate/context_data/valid/context_data_encoder_20.pkl`.
Use a PyTorch version supporting `torch.load(weights_only=True)`; CPU checks here
used PyTorch 2.7. The evaluation still requires the repository's real CUDA ops and
Waymo evaluation dependencies. No substitutes from the constructor check are used.

From `llm_augmented_mtr/tools`:

```bash
python test.py \
  --cfg_file cfgs/waymo/mtr+20_percent_data_legacy_candidate.yaml \
  --ckpt /path/to/checkpoint_epoch_29.pth \
  --dataset_type valid \
  --batch_size 4 --workers 2 \
  --extra_tag legacy_candidate_full_validation \
  --save_to_file
```

This config selects the standard full validation info list. Log its actual scene
and agent counts. Compare only runs with matching sample lists and metric API
versions. Do not label this as the archived subset or an exact paper reproduction.
An intended experiment without recovered old context data should be described as
a legacy-checkpoint candidate using the public retrieval-context input adapter.
The candidate is inference-only; it deliberately rejects training mode.

This command is provided for the recipient to try. We have **not run it on WOMD**
and have not downloaded evaluation data. Parameter matching, the public strict
loader and the production context adapter are checked separately on CPU.
