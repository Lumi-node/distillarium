#!/usr/bin/env python3
"""README figures for Distillarium. Run: python3 figures.py (writes into ..).

Every number in a figure comes from the repository:
  - 15 tools, 3-6 per call: TOOL_CATALOG in distillery_pkg/src/distillarium/teacher/gemini.py
    and mash.tools_per_call in distillery_pkg/recipes/needle.tool-calling-v1.yaml
  - 1,000 examples, 90/10 cut, 8 epochs: distillery_pkg/recipes/needle.tool-calling-v1.yaml
  - 20.7M parameters: site/src/data/cellar.json and the recipe's header comment
  - the example request and call: "samples" in site/src/data/cellar.json
  - .pt and ONNX: distillery_pkg/src/distillarium/bottling/exporters.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figkit import Fig  # noqa: E402

OUT = HERE.parent


def pipeline() -> Fig:
    """One run of the Needle recipe, with each stage's project name and its plain meaning."""
    f = Fig(
        760, 452,
        "One run of the Needle recipe. The teacher, Gemini 2.5 Flash, writes 1,000 example "
        "requests with the right tool call for each: this is the Mash. 900 of them train a "
        "new small model in the Still. The result is the Spirit, a 20.7-million-parameter "
        "model. Its Proof is its tool-name accuracy on the 100 held-out examples. Bottling "
        "exports it as a PyTorch or ONNX file, which runs without the teacher.",
    )
    f.tag(24, 22, "One run of the Needle recipe (tool calling)")

    y1, h1 = 46, 78
    f.box(24, y1, 200, h1, "Teacher", "Gemini 2.5 Flash, shown 3 to 6 of 15 tools per call",
          id="teacher")
    f.box(286, y1, 184, h1, "Mash", "the training examples: 1,000 requests and their calls",
          id="mash")
    f.link("teacher", "mash", "writes")

    # One example from the Mash, beside it.
    gx, gy, gw, gh = 500, 38, 236, 96
    f.group(gx, gy, gw, gh, "one example")
    f.text(gx + 12, gy + 42, "“Text my wife, ‘Don’t forget the milk!’”",
           "q", width=gw - 24)
    f.text(gx + 12, gy + 80, "send_message(contact=wife, …)", "code")
    f.leader([(470, y1 + h1 / 2), (gx, y1 + h1 / 2)])

    y2, h2 = 214, 78
    f.box(24, y2, 200, h2, "Still", "the training run: 8 epochs on 900 examples", id="still")
    f.box(286, y2, 184, h2, "Spirit", "the small model: 20.7 million parameters",
          kind="accent", id="spirit")
    f.box(536, y2, 200, h2, "Proof", "its score: tool-name accuracy on the 100 held-out examples",
          id="proof")

    split_y = 172
    f.arrow((332, y1 + h1), (124, y2), "900 to train", via=[(332, split_y), (124, split_y)],
            _ends=("mash", "still"))
    f.arrow((424, y1 + h1), (636, y2), "100 held out", via=[(424, split_y), (636, split_y)],
            dashed=True, _ends=("mash", "proof"))
    f.link("still", "spirit")
    f.link("spirit", "proof", "scored")

    y3, h3 = 340, 66
    f.box(286, y3, 184, h3, "Bottling", "export: a .pt or ONNX file", id="bottle")
    f.link("spirit", "bottle")

    f.text(24, 438, "The teacher only writes the Mash. The bottled Spirit runs without it.", "say")
    return f


if __name__ == "__main__":
    print(pipeline().save(OUT / "pipeline"))
