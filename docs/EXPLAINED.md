# Weeks 1–2 explained (read this before Thursday)

This file explains what each script does, why it does it, and how to answer
the questions your supervisor is likely to ask.

## The big picture

```
download_data.py  ->  week1_sample.py  ->  build_dataset.py  ->  dataset_stats.py
 (get the files)      (compare museums)    (clean, pick 2,000)    (numbers + charts)
```

## 1. `download_data.py`: getting the data

- Both museums publish their whole collection as one CSV file on GitHub.
- We download the file instead of calling the API 2,000+ times. It is faster, there is no
  rate limit, and the data cannot change while we work, so results can be reproduced.
- The files use **Git LFS** (large file storage). The normal GitHub link gives a tiny
  "pointer" text file, so we use the `media.githubusercontent.com` address, which gives the real file.
- `stream=True` + `iter_content` writes the file in 1 MB chunks, so a 340 MB file doesn't fill your RAM.

## 2. `week1_sample.py`: which museum?

- Takes 100 random **open-licence** records from each museum. These are the ones we are allowed to show.
- `random_state=42` is the **seed**: the "random" sample is the same every time, so anyone can check our numbers.
- For each field the project needs, it counts the % of records where it is filled.
  `is_filled` treats empty strings as missing too, not just `NaN`.
- **Result:** The Met has 0% descriptions because the field does not exist. Cleveland has 46%.
  Method A is a text method, so it needs text. That decided it.

## 3. `build_dataset.py`: cleaning

| Step | Concept you should be able to explain |
|---|---|
| CC0 only | CC0 = public domain, so free to use and show |
| Has description + image | Method A needs text; the app needs a photo |
| 3-D objects only | We recommend *artifacts*; prints and paintings are a different kind of object |
| Clean HTML, then remove duplicates | Some descriptions contain `<em>` tags. Cleaning first means two texts that differ only in tags count as duplicates. Duplicates would get cosine similarity = 1.0, a fake "perfect match" |
| ≥ 25 words | TF-IDF needs enough words to compare |
| Normalise culture | `"Greece, Attica, 5th century"` → `Greece`. Method B needs exact matches, so the labels must be short and consistent |
| Normalise material | Keyword rules. We take the keyword that appears **earliest**, because museums write the main material first. Glaze words are removed first, so "tin-glazed earthenware" is Ceramic, not Tin |
| Period from date | Cleveland has no period field. We take the middle of the date range and put it in one of 9 time bands |
| Stratified sample | Picks 2,000 while keeping each department's share. A plain random sample could over-represent big departments by chance |

**Fair comparison:** the `text` column (title + description) is what Method A reads.
Culture, material and period are separate columns, and only Method B uses them.

## 4. `dataset_stats.py`: proving the data works

- Counts, word lengths and charts for the slides.
- **The gate check:** for every artifact, it counts how many other artifacts share at
  least 2 of the 3 metadata fields. 99% have 5 or more. If most artifacts had *no*
  metadata neighbours, Method B could never change the ranking, and the research
  question would be pointless.

## Likely questions, with short answers

**"Why did you change from The Met?"**
The Met's open data has no description field. Method A compares texts, so it would only
see titles like "Terracotta fragment of a kylix". Cleveland has full descriptions, and the topic and method stay the same.

**"Isn't 2,000 too small?"**
It's enough for TF-IDF, and it keeps the evaluation possible: I judge the top 5 for about
30 artifacts by hand in Week 6. The script can make a bigger set by changing `TARGET_SIZE`.

**"Your period is made up?"**
It comes from the museum's own date fields, which are 100% filled. It's a coarser label
than a named period like "Classical", and that is a limitation I'll mention in the report.

**"Doesn't the description already mention the material?"**
Often, yes. That's part of what the experiment measures: if the text already carries the
metadata, Method B will add little. Both outcomes answer the research question.

**"Why seed 42?"**
Any fixed number works. It only makes the random steps repeatable.

## Run it yourself before Thursday

```bash
cd museum-recommender
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python backend/data_pipeline/download_data.py
python backend/data_pipeline/week1_sample.py
python backend/data_pipeline/build_dataset.py
python backend/data_pipeline/dataset_stats.py
```

You should get exactly 2,000 artifacts and the same numbers as in `results/dataset_stats.txt`.
