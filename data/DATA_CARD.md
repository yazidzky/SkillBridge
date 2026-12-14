# SkillBridge data card

This folder lists every dataset used in the paper *SkillBridge: Integrating Semantic Matching and the Indonesian National Work Competency Standards for Job Vacancy Matching*, where it comes from, and the exact file in this repository. All checks below were made on 14 December 2026.

| # | Dataset | File in this repository | Rows | Original source | Licence |
|---|---------|-------------------------|------|-----------------|---------|
| 1 | Synthetic resumes | `cleaned_training_data.csv` | 10,000 | Kaggle, *AI Resume Analyzer – Job Role Prediction Dataset* (M. A. Nawaz), file `training_data.csv`, version 1: https://www.kaggle.com/datasets/trendcart/resume-dataset | MIT |
| 2 | Job vacancies (Glints) | `cleaned_job_5.csv` | 2,516 | Simaremare et al. (2023), *Indonesia Job Vacancy Dataset*, file `2015-2022/job-vacancy-dataset.csv` (63,870 rows): https://github.com/simaremare/indonesia-job-vacancy-dataset | CC0-1.0 |
| 3 | SKKNI competency units | `skkni_reference_clean.csv` | 662 (412 unit codes) | Official SKKNI portal of the Ministry of Manpower: https://skkni.kemnaker.go.id (collected by hand, May 2026) | Public government standard |
| 4 | Real CVs (anonymised) | `data/real_cv/realcv_43_anonymized.csv` | 43 | Collected by the research team with each owner's permission | Research use only |

## 1. Synthetic resumes

* `cleaned_training_data.csv` is `training_data.csv` from the Kaggle dataset with two extra columns added by the team: `resume_text_clean` (lower case, punctuation removed) and `skills_clean` (the `Skills` field as a list).
* Original columns: `Resume ID`, `Resume Text`, `Education`, `Experience Years` (0–13), `Skills`, `Job Role` (324 distinct roles), `Category` (42 categories).
* Note: the Kaggle description says 262 job roles, but the file itself (and Kaggle's own column summary) has 324 distinct roles. The paper reports what the file contains.
* The resumes are synthetic, so they are used only for training and testing; generalisation to real CVs is checked with dataset 4.

## 2. Job vacancies

* Every one of the 2,516 rows was traced back to the raw public file by its Glints link: 2,516 of 2,516 links are found in `2015-2022/job-vacancy-dataset.csv`.
* `job_postings_provenance.csv` gives, for each row of `cleaned_job_5.csv`, its Glints link and its row number in the raw file, so the subset can be rebuilt from the public file.
* Text fields (`title`, `requirement`, `description`) were lower-cased and stripped of punctuation; the other 15 columns are as in the source.

## 3. SKKNI units

* Columns: `Kode Unit` (unit code), `Judul Unit` (unit title), `Elemen Kompetensi` (competency element; one row per element), `Jabatan` (occupation).
* `skkni_unit_codes.csv` lists the 412 unit codes once each, with the title, the occupations and the number of elements. Any code can be searched on https://skkni.kemnaker.go.id to see the decree that sets it.

## 4. Real CVs

* 43 CVs of informatics students. Names, e-mail addresses, telephone numbers, URLs, social-media handles, street addresses and identification numbers were replaced by tags before analysis.
* Not used for training. The file that links anonymised IDs to people is kept by the team and is not published.
* `annotation_sheet_TEMPLATE.csv` and `annotation_jobs.csv` are for the planned human annotation; `model_scores_HIDDEN_from_annotators.csv` must not be shown to annotators.

## Not used any more

`skill_mapping_dictionary.csv` / `skill_mapping_dictionary_filled.csv` came from the first prototype. The filled file maps each of 114 skills to the single nearest SKKNI unit by embedding similarity, without restricting the unit to the right job cluster, and many pairs are wrong (for example *ruby* → "Menghitung Likuiditas", *java* → "Melakukan Penanganan Kerentanan"). The current model and API do not use it; the SKKNI evidence layer now compares a CV with the units of the posting's own cluster. The files are kept only so the old prototype can be reproduced.
