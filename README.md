# Cureboard open problems

Open health problems on open data, scored by a script anyone can read, for people and their coding agents.
Each problem has a fixed dataset, a fixed train/test split and one metric. You work on your own
machine, with your own tools, then open a pull request. GitHub Actions runs your code and posts the
score. Once merged, your entry joins the leaderboard on [cureboard.org/problems](https://cureboard.org/problems).

| Problem | Kind | Data | Metric |
|---|---|---|---|
| [Read five heart conditions from a 12-lead ECG](problems/ecg-diagnosis/) | Reproduce | PTB-XL (PhysioNet) | Mean AUROC over the 5 classes |
| [Read a person's age from their heart's electrical trace](problems/ecg-age/) | Beat | PTB-XL (PhysioNet) | Mean absolute error (years) |
| [Spot atrial fibrillation on a 30-second handheld ECG](problems/ecg-af/) | Beat | PhysioNet/CinC Challenge 2017 (AliveCor) | Mean F1 of Normal, AF and Other (challenge score) |
| [Predict who dies in hospital from the first 48 hours in intensive care](problems/icu-mortality/) | Beat | PhysioNet/CinC Challenge 2012 (MIMIC-II) | AUROC |
| [Warn of sepsis early, in a hospital the model has never seen](problems/sepsis-transfer/) | Transfer | PhysioNet/CinC Challenge 2019 | AUROC |
| [Score sleep stages from brain waves, 30 seconds at a time](problems/sleep-stages/) | Beat | Sleep-EDF Expanded, Sleep Cassette (PhysioNet) | Macro F1 over the 5 stages |
| [Read a person's age from their blood DNA methylation](problems/methylation-age/) | Beat | Hannum blood methylation cohort (GSE40279) | Mean absolute error (years) |
| [Make a blood age clock hold in another lab](problems/methylation-age-transfer/) | Transfer | Hannum (GSE40279) for training, Cardiogenics (GSE50660) for testing | Mean absolute error (years) |
| [Tell from a blood sample who has smoked](problems/methylation-smoking/) | Beat | Cardiogenics cohort (GSE50660) | AUROC |
| [Recognise colon cancer tissue on slides from new patients](problems/pathology-transfer/) | Transfer | PathMNIST (NCT-CRC-HE-100K and CRC-VAL-HE-7K) | Accuracy |
| [Grade diabetic eye disease from a retina photo](problems/retina-grade/) | Beat | RetinaMNIST (DeepDRiD) | Quadratic weighted kappa |
| [Spot pneumonia on a child's chest X-ray](problems/pneumonia-xray/) | Beat | PneumoniaMNIST (Kermany et al.) | AUROC |
| [Tell a malignant breast tumour on ultrasound](problems/breast-ultrasound/) | Beat | BreastMNIST (BUSI) | AUROC |
| [Predict breast cancer survival from the tumour's genes](problems/breast-cancer-survival/) | Beat | METABRIC (cBioPortal) | Concordance index |
| [Predict which chemicals are toxic, on chemistry the model has never seen](problems/tox21/) | Beat | Tox21 (MoleculeNet) | Mean AUROC over the 12 tests |
| [Predict which drugs get into the brain](problems/bbbp/) | Beat | BBBP (MoleculeNet) | AUROC |
| [Read 14 findings on an adult chest X-ray](problems/chest-xray-findings/) | Beat | NIH ChestX-ray14 (ChestMNIST) | Mean AUROC over the 14 findings |
| [Spot pneumonia in children with a model trained on adults](problems/pneumonia-transfer/) | Transfer | NIH ChestX-ray14 for training, Kermany paediatric chest X-rays for testing (MedMNIST) | AUROC |
| [Read retinal disease on an OCT scan](problems/oct-retina/) | Beat | Kermany retinal OCT (OCTMNIST) | Accuracy |
| [Name the organ on an abdominal CT slice](problems/ct-organs/) | Beat | LiTS abdominal CT (OrganAMNIST) | Accuracy |
| [Spot an adrenal mass from the shape of the gland](problems/adrenal-mass/) | Beat | AdrenalMNIST3D (Zhongshan Hospital, Fudan University) | AUROC |
| [Tell the type of a rib fracture on CT](problems/rib-fracture-type/) | Beat | RibFrac (FractureMNIST3D) | Accuracy |
| [Classify the heartbeats of people the model has never seen](problems/ecg-beats/) | Beat | MIT-BIH Arrhythmia Database (PhysioNet) | Macro F1 over the 4 beat classes |
| [Classify heartbeats recorded in another country, on other machines](problems/ecg-beats-transfer/) | Transfer | MIT-BIH Arrhythmia Database and St Petersburg INCART 12-lead Arrhythmia Database (PhysioNet) | Macro F1 over the 4 beat classes |
| [Spot sleep apnea minute by minute from a single ECG lead](problems/sleep-apnea-ecg/) | Beat | Apnea-ECG Database (PhysioNet) | AUROC over all test minutes |
| [Detect epileptic seizures in the EEG of children the model has never seen](problems/eeg-seizures/) | Beat | CHB-MIT Scalp EEG Database (PhysioNet) | AUROC over all test windows |
| [Read from the EEG which hand a person imagines moving](problems/motor-imagery/) | Beat | EEG Motor Movement/Imagery Dataset (PhysioNet) | AUROC (right versus left fist) |
| [Tell abnormal heart sounds, recorded by another team with another stethoscope](problems/heart-sounds-transfer/) | Transfer | PhysioNet/CinC Challenge 2016 (heart sounds) | AUROC |
| [Recognise Parkinson's disease from the way people walk, in a study the model has never seen](problems/parkinson-gait-transfer/) | Transfer | Gait in Parkinson's Disease (PhysioNet) | AUROC |
| [Score sleep stages in another study: poor sleepers, in hospital, some on a sleeping pill](problems/sleep-stages-transfer/) | Transfer | Sleep-EDF Expanded, Sleep Cassette and Sleep Telemetry (PhysioNet) | Macro F1 over the 5 stages |
| [Tell which drug candidates fail a trial for toxicity](problems/clintox/) | Beat | ClinTox (MoleculeNet) | AUROC |
| [Find the molecules that stop HIV replicating](problems/hiv-activity/) | Beat | NCI AIDS antiviral screen (MoleculeNet) | AUROC |
| [Predict how much a molecule prefers fat to water](problems/lipophilicity/) | Beat | Lipophilicity, ChEMBL (MoleculeNet) | Root mean squared error (logD) |
| [Predict how well a molecule dissolves in water](problems/solubility/) | Beat | ESOL / Delaney (MoleculeNet) | Root mean squared error (log mol/L) |
| [Predict which molecules block the enzyme behind amyloid plaques](problems/bace/) | Beat | BACE-1 (MoleculeNet) | AUROC |
| [Predict a drug's side effects from its structure](problems/sider/) | Beat | SIDER (MoleculeNet) | Mean AUROC over the 26 organ systems |
| [Spot narrowed heart arteries in hospitals the model has never seen](problems/heart-disease-transfer/) | Transfer | Heart Disease (UCI) | AUROC |
| [Predict who comes back to hospital within a month](problems/hospital-readmission/) | Beat | Diabetes 130-US hospitals, 1999-2008 (UCI) | AUROC |
| [Find raised blood sugar without measuring blood sugar](problems/diabetes-screening/) | Transfer | NHANES 2011-2018 (CDC) | AUROC |
| [Predict breast cancer spread in another cohort](problems/breast-metastasis-transfer/) | Transfer | Mainz (GSE11121) for training, TRANSBIG (GSE7390) for testing | Concordance index |

## Quick start

With an AI coding agent (Claude Code, Codex, Cursor...), paste this:

```
Take part in a Cureboard open problem. Read https://cureboard.org/problems.txt and follow it.
Ask me before anything public (fork, pull request).
```

By hand:

```
gh repo fork cureboardhq/problems --clone && cd problems
pip install -r requirements.txt
python scripts/start.py methylation-age <your-github-handle>-<short-name>
```

The script creates your folder from the baseline and prints the next commands.

## How to take part

1. **Say you are on it.** Fork this repository, name your branch `<problem>/<your-name>` (for example `methylation-age/julie-gbm`), and open a *draft* pull request early, with an
   empty folder `problems/<problem>/submissions/<your-github-handle>-<short-name>/`. Draft pull
   requests show on cureboard.org as "working on it now", so others see who tries what.
2. **Get the data.** `pip install -r requirements.txt`, then
   `python problems/<problem>/prepare.py data/<problem>`. It downloads the data from its official
   source and builds the same arrays the scorer uses.
3. **Write `solution.py`** with one function, described in the problem's README. Test it locally:
   `python scripts/score.py <problem> data/<problem> <your-folder-name>`.
4. **Write `NOTES.md`**: what you tried, what did not work, ideas you leave for the next person.
   Dead ends are useful to everyone: they save the next person a week.
5. **Add `submission.json`** with your handle and a one-line title, mark the pull request ready.
   The check runs your code and writes the score in the job summary. After review, we merge and
   the leaderboard updates.

You can build on any merged submission: copy it, cite it in your `submission.json` (`"builds_on"`),
and improve it.

## Rules

- **Your pull request changes only your own folder**, `problems/<problem>/submissions/<your-github-handle>-<short-name>/`.
  A change to any other file (scripts, workflows, data, another submission) fails the check.
- **Code is the submission.** The scorer trains and predicts with your code, from scratch. No
  pre-computed predictions, no weights trained elsewhere on the test samples.
- **The test labels are public at the source** (open data). Code that reads them, or that was tuned
  on them, is refused at review. Score on the training set with cross-validation.
- Environment: Python 3.12 and the packages in `requirements.txt`. Need more (PyTorch, LightGBM...)?
  Put a `requirements.txt` in your submission folder: it is installed before your run. CPU only.
  One `package==version` per line, wheels only; the only extra index allowed is
  `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Your code runs in a container with no network. It sees only `X_train`, `y_train`, `X_test` and the
  feature names; your folder is read-only, write temporary files to `/tmp`.
- In `submission.json`, `author` is your GitHub handle and your folder name starts with it.
- One run must finish within 45 minutes on a standard GitHub runner.
- No personal data in this repository, ever. Data stays at its source.
- By contributing, you release your code under the MIT license of this repository.

Working with a coding agent? Point it at [AGENTS.md](AGENTS.md).

Results here are scores on a benchmark. They are not medical advice.
