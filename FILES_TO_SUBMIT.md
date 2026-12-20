# Final checklist: what to submit to Spotter, what to upload to GitHub, what to keep private

**Recommended submission model: the original Hybrid** (`model.py` + `run.py`). The improved ensemble in `improved_model/` is only an alternative.
Nov-Dec accuracy is **not** known: no Nov-Dec actual values exist in your data. Spotter computes it after you submit.

## A. The 4 things you must send to Spotter
| # | Item | Where it is | Done? |
|---|---|---|---|
| 1 | Link to your GitHub repository (code, dependencies, run instructions) | the URL of your repo | [ ] |
| 2 | `validation_predictions.csv` (12,000 rows) | this folder (`1_UPLOAD_TO_GITHUB/validation_predictions.csv`) | [ ] |
| 3 | Report as PDF or DOCX containing validation, data split approach and `candidate_december.png` | `Freight_Rate_Final_Report.pdf` (or `.docx`); the chart is inside it | [ ] |
| 4 | Loom video, 2-3 minutes (link) | you record it (outline at the bottom) | [ ] |

## B. GitHub repository: mandatory files
| File | Status |
|---|---|
| `model.py`, `run.py`, `score.py`, `requirements.txt`, `README.md` | already uploaded by you |
| `data/december_chart_inputs.csv` (fixed December lane, predictions filled in) | already uploaded by you |
| `cv_results.csv` (validation results of the primary model) | already uploaded by you |
| `validation_predictions.csv`, `scorer_results/candidate_december.png` | upload from this folder |

## C. GitHub repository: optional supporting files (all in this folder, all safe to publish)
`Freight_Rate_Final_Report.pdf/.docx`, `model_comparison.csv`, `FILES_TO_SUBMIT.md`, `.gitignore` (**strongly recommended**), `data/README.md`, folders `improved_model/` (alternative model), `verification/` (backtests and checks), `audit/` (code audit).

## D. Public or private?
I have not seen Spotter's assessment instructions, so the safe default is: **the assessment's own datasets stay private** unless the instructions clearly allow publishing them. If in doubt, ask Spotter.
| Safe for a public repo | Keep private (never upload publicly) |
|---|---|
| all `.py` code, `requirements.txt`, `README.md` | `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` (Spotter's datasets) |
| `cv_results.csv`, `model_comparison.csv`, experiment logs and charts | the assessment PDF / email instructions |
| report PDF/DOCX | `verification/backtest_W1_*.csv` and `verify_output.txt` (copies of rows from the training data) |
| `validation_predictions.csv` and `data/december_chart_inputs.csv` (your predictions and 31 fixed lane rows) | `verification/*_FULL_with_sample_rows.md` |
The private files are in `2_KEEP_PRIVATE_LOCAL_ONLY/`. The `.gitignore` in this folder tells GitHub to skip them, so even if you copy them next to your code they will not be uploaded by git. (If you upload through the website by drag-and-drop, `.gitignore` is **not** applied, so simply never drag the private folder.)
Alternative: make the repo **Private** and invite the reviewer; ask Spotter whether that is acceptable.

## E. Upload steps for a beginner (GitHub website)
1. Unzip `Spotter_Final_Package.zip`.
2. Open your repository on github.com. Click **Add file -> Upload files**.
3. On your computer open the folder `1_UPLOAD_TO_GITHUB`. Select everything **inside** it (Ctrl+A on Windows, Cmd+A on Mac), drag it into the browser window. Folders keep their structure. (Mac hides `.gitignore`; to show hidden files press Cmd+Shift+period. If you cannot see it, add it later with **Add file -> Create new file**, name it `.gitignore`, and paste the text from the file.)
4. GitHub accepts up to 100 files per upload. This folder has 85, so one upload works. If the page struggles, upload in two rounds: first the loose files plus `scorer_results` and `data`, then `improved_model`, `verification`, `audit`.
5. Type a message such as `Add predictions, report, supporting files` and click **Commit changes**.
6. Do **not** upload anything from `2_KEEP_PRIVATE_LOCAL_ONLY/`.
7. Check your work: refresh the repo page; the README should display under the file list; open the `data` folder: it must contain only `december_chart_inputs.csv` and `README.md`; open the repo link in a private/incognito window to make sure reviewers can see it.
8. If you ever uploaded a private file by mistake: deleting it is not enough (it stays in the history). Delete the repository and create a new one, or switch it to Private immediately.

## F. To run the code on your own computer
Copy the three files from `2_KEEP_PRIVATE_LOCAL_ONLY/data/` into the `data/` folder of your local project, then:
```bash
python -m pip install -r requirements.txt
python run.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Expected: `Validated 12,000 final predictions.` and `Validated 31 fixed December predictions.` Warning: `run.py` rewrites `validation_predictions.csv`, `data/december_chart_inputs.csv` and `cv_results.csv` with identical values.

## G. Loom outline (2-3 minutes)
1. Task and data; why validation is time-based (train Jan-Oct, validation Nov-Dec has no labels, 8 unseen cities).
2. Model: Huber linear stage + gradient-boosted residual; cleaning (negative/missing weights, outliers kept).
3. Results: rolling Jul-Oct MAE 101.7, MAPE 4.39%; better than GBM-alone, random forest, Huber; December chart explained (weekday pattern only).
4. Honest limits: Nov-Dec accuracy unknown until scored; extreme rates cause about 57% of error; improved ensemble kept as alternative because it did slightly worse in the calm Sep-Oct backtest.
