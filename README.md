# Predicting Term-Deposit Subscriptions: Machine Learning Project

Project 3 of the AI Mastery Capstone (Machine Learning Foundations). This is a supervised binary classification task: predict, before a sales call is made, whether a bank client will subscribe to a term deposit. The notebook compares a baseline, a logistic regression and a random forest, tunes the random forest and evaluates it on a held-out test set. It also checks how the model performs across age groups and on later calls than it was trained on.

**Dataset:** Bank Marketing (with social/economic context), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/222/bank+marketing (Moro, Cortez & Rita, 2014, CC BY 4.0). The file `bank-additional-full.csv` has 41,188 calls and 21 columns, separated by semicolons.

## Files

- `modeling.ipynb`: the full workflow, from loading and preprocessing to training and evaluation
- `module_summary.pdf`: the written report with citations, in APA 7 student-paper layout
- `module_summary.docx`: Word version of the same report
- `report/`: the report text (`report_content.py`) and the course APA 7 template, and the script that fills the template and exports the PDF with Pages on macOS (`.venv/bin/python report/apa_report.py .`)
- `bank-additional-full.csv`: the original dataset
- `figures/`: figures saved by the notebook
- `requirements.txt`: exact package versions (`pip freeze`)

## How to run

```bash
python3.15 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook modeling.ipynb
```

Then choose **Kernel → Restart Kernel and Run All Cells**. A full run takes a few minutes. Built and tested with Python 3.15, which the pinned package versions need.
