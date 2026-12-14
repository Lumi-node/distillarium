# Changelog

## 0.1.2

- `taste()` can score the teacher on the same examples (`teacher=`) and flag metrics that got
  worse since an earlier run (`previous=`).
- A loader for the Berkeley Function Calling Leaderboard data (`tasting/bfcl.py`). No score has
  been run with it.
- `load_spirit(path, recipe=..., tokenizer=...)` also reads a training checkpoint written by
  `FunctionCallTrainer.save_checkpoint`, the layout of the `needle-0.1.0.pt` download. Before,
  it raised a `KeyError` on such a file. The recipe is needed for the head count; a tokenizer is
  needed to run text. Files are read with the tensors-only reader first.
- `distillery bottle --format onnx` no longer needs the `onnxscript` package with PyTorch 2.9 or
  later: the export uses the TorchScript exporter.
- Saved Spirits record the installed package version instead of `0.1.0`.
- The package description no longer says "any task"; one task, tool calling, is implemented.
- The reference recipe's header states the recorded scores with their caveat (78 in the site
  catalogue; an earlier header said 67; the repository cannot say which run produced which).
- Documentation and site copy corrected where the code does not support it.

Releases 0.1.0 and 0.1.1 predate this file.
