# UIL: Universal Intelligence Layer

UIL is a research system for tabular machine learning. It wraps ordinary
learners (XGBoost, random forest, KNN, and a readable symbolic classifier) with
a "cognitive layer" that records training decisions, mines rules from them,
tests causal hypotheses, and keeps the resulting knowledge in an event-sourced,
editable history.

![The UIL start page](docs/screenshots/site.png)

## What the experiments show

This project reports its negative results as plainly as its positive ones.

- **The cognitive layer does not improve accuracy.** At default settings,
  removing any of its parts changed no predictions in the audit. When rules were
  mined and applied, the average effect was slightly negative.
- **The search loop is expensive for no measured gain.** It cost roughly 3,900
  times one ordinary fit of the same learner.
- **Parity with XGBoost has not been demonstrated.** The paired comparison is
  too small to resolve a difference of 0.01.
- **The fitted model is readable and editable.** The exported law reproduces the
  sparse linear model's predictions, and this is covered by a round-trip test.
- **Outside knowledge can help under distribution shift.** Editing the law gave
  +0.314 accuracy when a planted artifact misled the model. The "expert" was a
  program that knew about the artifact, not a human participant.

`CLAUDE.md` holds the full measurements, caveats and known bugs. The `results/`
folder it cites is not included in this repository.

## Layout

| Path | Contents |
|---|---|
| `core/` | Optimizer, classifier registry, normalization, missing data |
| `adapters/` | Learner adapters, including the symbolic classifier |
| `cognition/` | Journal, rule miner, knowledge graph, causal engine, version store |
| `search/` | PSO and architecture search |
| `experiments/` | Benchmarks, ablations and audits |
| `tests/` | Test suites |
| `webui/`, `desktop.py` | Web console and desktop app |
| `academic_v2/`, `claude_generated_files_and_plans/` | Research and planning documents |

## Running it

The code imports itself as `figpso_uil`, so clone it into a folder with that
name and run commands from the parent folder:

```bash
git clone https://github.com/KiritoKageyama/uil.git figpso_uil
pip install numpy scipy "scikit-learn<1.10" xgboost -r figpso_uil/requirements-webui.txt

python figpso_uil/tests/test_law_fidelity.py
python -m uvicorn figpso_uil.webui.backend.main:app --port 8000
```

scikit-learn 1.10 removed an option that UIL's symbolic classifier uses, so stay
below that version for now. These steps were tested on Windows with Python 3.12
and scikit-learn 1.9.1.

Then open http://localhost:8000. See `RUN_UI.md` for more on the web console.

![Mission Control after a run on the breast cancer dataset](docs/screenshots/mission-control.png)

This is one run on one data split, so its accuracy is an example, not a benchmark.

![The principles and causal hypotheses UIL holds after that run](docs/screenshots/principles.png)

## Contributing and contact

This project is open to corrections, improvements, new ideas and
collaboration. If you find a mistake or want to work on something together,
open an issue or a pull request, or write to
[ecis.survey.supportmail@gmail.com](mailto:ecis.survey.supportmail@gmail.com).

## Licence

UIL is released under the [MIT License](LICENSE). Third-party media in
`webui/frontend/assets/` stays under its original terms.
