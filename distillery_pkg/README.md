<h1 align="center">
  <img src="https://raw.githubusercontent.com/Lumi-node/distillarium/master/site/public/favicon.svg" width="64" height="64" alt="Distillarium logo, a small pixel-art flask" /><br/>
  Distillarium
</h1>

<p align="center">
  <strong>Distillarium trains a small model for one narrow job, such as choosing a tool call, on examples that a large hosted model writes, so the job can run locally without the large model's API.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/distillarium/"><img src="https://img.shields.io/pypi/v/distillarium.svg?color=e8c547&label=pypi" alt="PyPI"/></a>
  <a href="https://pypi.org/project/distillarium/"><img src="https://img.shields.io/pypi/pyversions/distillarium.svg?color=ffa432" alt="Python"/></a>
  <a href="https://github.com/Lumi-node/distillarium/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-MIT-6abe30.svg" alt="MIT"/></a>
  <a href="https://distillarium.app"><img src="https://img.shields.io/badge/site-distillarium.app-c97d3b.svg" alt="Site"/></a>
</p>

**Status:** alpha (0.1). One task is implemented, tool calling, and Gemini is the only teacher.
The reference model's scores come from 100 held-out examples written by the same teacher; no
public benchmark has been run.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Lumi-node/distillarium/master/docs/assets/figures/pipeline-dark.svg">
    <img src="https://raw.githubusercontent.com/Lumi-node/distillarium/master/docs/assets/figures/pipeline-light.svg" alt="One run of the Needle recipe. The teacher, Gemini 2.5 Flash, writes 1,000 example requests with the right tool call for each: this is the Mash. 900 of them train a new small model in the Still. The result is the Spirit, a 20.7-million-parameter model. Its Proof is its tool-name accuracy on the 100 held-out examples. Bottling exports it as a PyTorch or ONNX file, which runs without the teacher." width="792">
  </picture>
</p>

A pipeline step that sends the same narrow request to a hosted model many times a day, such as
choosing which tool to call, pays for every call and needs the provider to be up. Distillarium
replaces that step with a small model of its own. A large model (the **teacher**) writes labelled
examples of the task; a new small model (the **student**) is trained on them from scratch, scored
on examples it did not train on, and exported. The student sees only the examples, never the
teacher's weights or probabilities. The project names each stage after distilling spirits, and
the figure gives the plain meaning of each name. One model has been made this way and scored:
Needle, for tool calling ([results](#results-needle-the-reference-spirit)).

## Try it

The teacher is Gemini, so a Google API key is needed. The recipe files are in this repository,
not in the package. The package installs as `distillarium`; its command is `distillery`.

```bash
pip install "distillarium[gemini]"
git clone https://github.com/Lumi-node/distillarium
cd distillarium
export GOOGLE_API_KEY=...
distillery distill distillery_pkg/recipes/needle.tool-calling-v1.yaml
```

The run asks Gemini for 10 examples at a time until it has 1,000 and writes them to
`spirits/mash_needle_tool-calling.jsonl`. It then trains the student (on a GPU if PyTorch finds
one, otherwise on the CPU), prints the Tasting Notes (tool-name accuracy, exact-call accuracy,
argument-key F1 and four sample predictions) and saves the Spirit as
`spirits/needle_tool-calling.pt`. The recipe's header comment puts one run at about 27 minutes
and about $0.30 of Gemini usage.

Then:

```bash
distillery cellar                                             # list the Spirits in spirits/
distillery taste spirits/needle_tool-calling.pt --mash new_examples.jsonl
pip install "distillarium[onnx]"
distillery bottle spirits/needle_tool-calling.pt --format onnx   # writes spirits/needle.tool-calling.onnx
```

`taste` scores a Spirit on a file of new examples in the same format as the Mash: one JSON object
per line with `utterance`, `tools` and `target_call`. Do not taste on the Mash the Spirit was
trained from; 900 of its examples are training data.

## How it works

**The recipe** is one YAML file that sets every stage: the teacher, how many examples to make,
the student's size, the split, the training run and the tasting. The reference recipe is
[`distillery_pkg/recipes/needle.tool-calling-v1.yaml`](https://github.com/Lumi-node/distillarium/blob/master/distillery_pkg/recipes/needle.tool-calling-v1.yaml).

**The teacher writes the Mash.** For each call, the Gemini teacher picks 3 to 6 tools from a
catalogue of 15 (`send_message`, `set_timer`, `get_weather`, `transfer_money` and others, in
[`teacher/gemini.py`](https://github.com/Lumi-node/distillarium/blob/master/distillery_pkg/src/distillarium/teacher/gemini.py)) and asks for 10
realistic requests with the correct call for each, about one in five chaining two calls. Each
example is a request, the tools offered, and the call.

**The Still trains a new student.** A WordPiece tokenizer is trained on the Mash, then a small
transformer is trained from random weights on 90% of the examples. Each of its layers attends to
the request and the call written so far, attends to the names, descriptions and parameters of the
tools on offer, and has a gated feed-forward (GLU) block
([`engine/core.py`](https://github.com/Lumi-node/distillarium/blob/master/distillery_pkg/src/distillarium/engine/core.py)).

**Tasting gives the Proof.** For each held-out request the Spirit writes a call, sampling only
tokens that can appear in JSON, and the call is compared with the teacher's. Tool-name accuracy
counts the right tool; exact-call accuracy needs every argument right as well; argument-key F1
scores the argument names. The Proof is the tool-name accuracy times 100.

**Bottling exports it.** `pytorch` writes one `.pt` file with the weights, tokenizer, recipe and
scores. `onnx` writes the network alone (inputs `input_ids` and `schema_ids`, output `logits`);
the tokenizer and the decoding loop stay in the Python package. These are the two formats the
code implements.

### A small model or a fine-tune

Fine-tuning, full or with LoRA, adapts an existing model and keeps its size, so the result needs
the same hardware as the base model. Distillarium trains a new model of the size the recipe sets,
20.7 million parameters for Needle, that does one task. The price is generality: a Spirit does
only the task in its recipe, and it can only be as good as the teacher's examples. It does not
suit open-ended generation or multi-step reasoning.

## Results: Needle, the reference Spirit

Needle picks a tool call for a request from the 3 to 6 tools offered. It follows
[cactus-compute/needle](https://github.com/cactus-compute/needle), which distilled Gemini tool
calling into a small model.

| | Needle | Recorded in |
|---|---|---|
| Teacher | `gemini-2.5-flash`, temperature 0.9 | recipe |
| Mash | 1,000 examples: 900 for training, 100 held out | recipe |
| Student | 8 layers, width 384, 6 attention heads; 20.7M parameters | recipe; `site/src/data/cellar.json` |
| Training | 8 epochs, batch 16, learning rate 3e-4 | recipe |
| Tool-name accuracy (Proof) | 78% | `site/src/data/cellar.json` |
| Argument-key F1 | 0.73 (precision 0.85, recall 0.64) | `site/src/data/cellar.json` |
| Exact-call accuracy | 3% | `site/src/data/cellar.json` |
| Cost and time of one run | about $0.30 of Gemini usage, about 27 minutes | recipe header comment |

"Recipe" is [`distillery_pkg/recipes/needle.tool-calling-v1.yaml`](https://github.com/Lumi-node/distillarium/blob/master/distillery_pkg/recipes/needle.tool-calling-v1.yaml).

Conditions:

- The 100 held-out examples were written by the same teacher as the training data. The scores
  measure agreement with Gemini on Gemini's own synthetic requests, not accuracy on real users'
  requests. Where an example chains two calls, only the first is scored.
- One run. At 100 examples a 95% interval around 78% runs from about 69% to 85%, and the tasting
  samples its output at temperature 0.7, so a re-run gives a somewhat different score.
- The repository holds no run log. The scores are recorded in the site's catalogue
  ([`site/src/data/cellar.json`](https://github.com/Lumi-node/distillarium/blob/master/site/src/data/cellar.json)). An earlier version of the recipe's
  header comment gave a Proof of 67 for the same recipe; the repository does not say which run
  produced 67 or 78, so the two are not reconciled and the header now states 78 as recorded
  with that caveat. The checkpoint offered for download ends at a training loss of 0.707, while
  the catalogue records 0.732 for the final epoch, so the download may come from a different
  run than the scores.
- Argument values are the weak point: exact-call accuracy is 3%. The project attributes this to
  the WordPiece tokenizer, which puts spaces between word pieces when it decodes JSON values.

Not measured: a public benchmark (a loader for the Berkeley Function Calling Leaderboard is in
[`tasting/bfcl.py`](https://github.com/Lumi-node/distillarium/blob/master/distillery_pkg/src/distillarium/tasting/bfcl.py), with no score yet); the
teacher's own score on the held-out examples; speed or memory on a CPU; an ONNX export of Needle.

The file offered for download on the site's [Needle page](https://distillarium.app/cellar/needle),
`needle-0.1.0.pt` (249 MB), is a training checkpoint written by `FunctionCallTrainer.save_checkpoint`:
weights (20,742,144 parameters, vocabulary 3,482), optimizer state and loss history. It has no
tokenizer and no recipe, and the number of attention heads is not stored in the weights.
`distillery taste` and `distillery cellar` cannot open it. In 0.1.2 `load_spirit` can load its
weights onto the CPU when given the recipe (6 heads for Needle):

```python
from distillarium import load_spirit

spirit = load_spirit("needle-0.1.0.pt", recipe="distillery_pkg/recipes/needle.tool-calling-v1.yaml")
```

The model then runs, but text cannot be encoded or decoded, because the tokenizer was trained on
the original Mash and is not in the file or the repository. Passing `tokenizer=` (a
`FunctionCallTokenizer` or a saved Hugging Face tokenizer folder with the same 3,482 tokens)
completes it. The repository has no such tokenizer, so no Needle prediction on text has been
made from this file. To get a working Needle Spirit, run the recipe, or publish the tokenizer or a
`Spirit.save` file for this model.

## Reference

### Install

```bash
pip install distillarium            # core: PyTorch, Transformers, tokenizers
pip install "distillarium[gemini]"  # the Gemini teacher (google-genai)
pip install "distillarium[onnx]"    # ONNX bottling (onnx, onnxruntime)
```

Python 3.10 or later. PyPI has 0.1.1; this repository is at 0.1.2, which adds the teacher
baseline and the regression check to `taste()`, the BFCL loader, loading of training checkpoints
in `load_spirit`, and an ONNX export that works with current PyTorch (see
[CHANGELOG.md](https://github.com/Lumi-node/distillarium/blob/master/CHANGELOG.md)). To use 0.1.2 before it is on PyPI, install from the clone:
`pip install -e "./distillery_pkg[gemini]"`.

### Command line

| Command | What it does |
|---|---|
| `distillery distill RECIPE [--out DIR] [--mash FILE] [--quiet]` | Make the Mash (or reuse `--mash`), train, taste, save `DIR/<name>.pt` (default `spirits/`) |
| `distillery taste SPIRIT --mash FILE [-n N] [--json]` | Score a Spirit on up to N examples from FILE (default 100) |
| `distillery bottle SPIRIT [--format pytorch\|onnx] [--out PATH]` | Export a Spirit |
| `distillery cellar [--dir DIR]` | List the Spirits in DIR (default `spirits/`) with Proof, parameter count and final loss |

### Python API

```python
from distillarium import Recipe, bottle, distill, taste

recipe = Recipe.from_file("distillery_pkg/recipes/needle.tool-calling-v1.yaml")

spirit = distill(recipe, out_dir="spirits/")  # makes the Mash, trains, tastes
print(spirit.proof, spirit.metrics["arg_key_f1"])
spirit.save("spirits/needle.pt")

notes = taste(spirit, eval_data_path="new_examples.jsonl", held_out=100)
print(notes["tool_name_accuracy"], notes["exact_call_accuracy"])

bottle(spirit, format="onnx", out="spirits/needle.onnx")  # needs distillarium[onnx]
```

`load_spirit(path)` reads a saved Spirit back (and, with `recipe=`, a training checkpoint, as above). In 0.1.2, `taste(..., teacher="gemini")` also
scores the teacher on the same examples, and `previous=` flags metrics that got worse since an
earlier run.

### The distillation vocabulary

| Term | Meaning |
|---|---|
| **Recipe** | The YAML file that sets the teacher, Mash, student, cuts, Still and tasting. The fields `teacher.temperature`, `still.optimizer`, `still.grad_clip`, `tasting.metrics`, `tasting.decode` and `bottling` are stored but not read: the code uses temperature 0.9 for the teacher, AdamW, gradient clipping at 1.0, temperature 0.7 when tasting, and the format given on the command line |
| **Teacher** | The large model that writes the examples (Gemini in 0.1) |
| **Mash** | The training examples the teacher writes: a JSONL file of requests, tools offered and calls |
| **Cuts** | The split of the Mash into training and held-out examples (90 / 10 for Needle) |
| **The Still** | The training run |
| **Spirit** | The trained small model, saved with its tokenizer, recipe and scores |
| **Tasting Notes** | The evaluation: the metrics and sample predictions on held-out examples |
| **Proof** | The headline score times 100: tool-name accuracy for tool calling |
| **Bottling** | Export to a `.pt` file or to ONNX |
| **The Cellar** | A collection of Spirits: `spirits/` locally, or the [catalogue on the site](https://distillarium.app/cellar) |

The site's glossary also names the cuts **Hearts** (training examples), **Heads** (held-out
examples) and **Tails** (hard cases set aside for review), and uses **Aging in Casks** for
continued training on a new Mash. Tails and Aging are not in the code yet.

### The Cellar

The site's Cellar lists Needle and three more Spirits: PII Guard, Claimant and Routor. Those three
are plans: their recipes and weights are not in this repository, and their listed scores are not
measurements.

### Repository layout

```
distillarium/
├── distillery_pkg/             the Python package, published as `distillarium`
│   ├── pyproject.toml
│   ├── src/distillarium/
│   │   ├── engine/             student transformer, tokenizer, trainer, decoding
│   │   ├── teacher/            teacher backends (Gemini)
│   │   ├── tasting/            evaluator, BFCL loader
│   │   ├── bottling/           exporters (PyTorch, ONNX)
│   │   ├── cli.py              the `distillery` command
│   │   └── pipeline.py         distill(), taste(), bottle()
│   ├── recipes/                reference recipes
│   ├── tests/
│   └── release.sh              local PyPI release helper
├── site/                       Astro site for distillarium.app
│   ├── src/data/cellar.json    the catalogue of Spirits shown on the site
│   ├── src/pages/              landing page, cellar, docs, how, why, glossary, use cases
│   └── wrangler.toml           Cloudflare Pages configuration
├── docs/assets/figures/        README figures and the script that draws them
├── .github/workflows/
│   ├── deploy-site.yml         builds site/ and deploys it to Cloudflare Pages
│   └── publish-pypi.yml        publishes the package on a `v*.*.*` tag
└── DEPLOY.md                   deployment playbook for the site and the package
```

### Development

```bash
git clone https://github.com/Lumi-node/distillarium
cd distillarium

# Install the package editable
pip install -e "./distillery_pkg[gemini,dev]"

# Run the tests
cd distillery_pkg && pytest tests/ -p no:anchorpy

# Build the site locally
cd ../site && npm install && npm run dev    # http://localhost:4321

# Release a new package version
cd ../distillery_pkg
# bump the version in pyproject.toml and src/distillarium/__init__.py, then:
./release.sh check        # build + twine check (no upload)
./release.sh test         # publish to TestPyPI
./release.sh publish      # publish to PyPI (asks for confirmation)
```

Pushing a tag such as `v0.1.2` also publishes, through `.github/workflows/publish-pypi.yml`
(PyPI Trusted Publishing, environment `pypi`). PyPI shows `distillery_pkg/README.md`, which is a
copy of this file with absolute links; refresh it before a release.

The ONNX export uses PyTorch's TorchScript exporter, which recent PyTorch releases mark as
deprecated. On a machine with many cores, a tiny CPU run can take minutes unless
`OMP_NUM_THREADS` is set (for example to 4).

See [DEPLOY.md](https://github.com/Lumi-node/distillarium/blob/master/DEPLOY.md) for the Cloudflare Pages and R2 deployment playbook, and
[CONTRIBUTING.md](https://github.com/Lumi-node/distillarium/blob/master/CONTRIBUTING.md) for pull requests.

### Contributing a Spirit to the public Cellar

1. Fork this repository.
2. Write a recipe at `distillery_pkg/recipes/<your-spirit-name>.yaml`.
3. Run `distillery distill distillery_pkg/recipes/<your-spirit-name>.yaml`.
4. Taste it on examples it was not trained on (`distillery taste`).
5. Add an entry to `site/src/data/cellar.json` with its scores and a download URL.
6. Open a pull request with the Spirit's `.pt` file, or a link to where it is hosted.

An entry should list the Spirit's scores and sample predictions, failures included, as Needle's
does.

### Roadmap

Plans, not done:

- 0.2: Claude teacher, GGUF export, byte-level BPE tokenizer (for argument values)
- 0.3: classification Spirits, RAG-routing Spirits
- 0.4: quantization-aware distillation
- 0.5: browser (WebAssembly) bottling
- 1.0: hosted distillation as a service

## License

MIT. See [LICENSE](https://github.com/Lumi-node/distillarium/blob/master/LICENSE).

## Citing

```bibtex
@software{distillarium2026,
  title  = {Distillarium: train a small model for one narrow task from a large model's examples},
  author = {The Distillery},
  year   = {2026},
  url    = {https://distillarium.app}
}
```
