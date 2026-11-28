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
Never use that path as a model-evaluation command. The production model factory
has not been switched to this candidate.

Full evaluation commands will be added only after integration and input semantics
are validated. The MTR metric implementation can stay the same while evaluated
sample lists differ; both must be recorded independently.
