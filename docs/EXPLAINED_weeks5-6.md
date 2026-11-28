# Weeks 5–6 explained: Method C, photo search, accounts, evaluation

Read this before the final presentation. Each step says what was done, why, and the numbers to quote.

## Step 1. `build_embeddings.py`: Method C (deep learning)

**What it does.** Downloads a small copy (256 px) of every artifact photo into `data/images/<id>.jpg`
(19,080 of the 20,000 artifacts have a photo), then turns every artifact into two lists of numbers ("vectors"):

| Vector | Model | Size | What it captures |
|---|---|---|---|
| Text | all-MiniLM-L6-v2 (a small BERT, Sentence-Transformers) | 384 numbers | the *meaning* of the text: "jug" is close to "pitcher" |
| Photo | CLIP ViT-B/32 (OpenAI) | 512 numbers | what the object *looks like*; CLIP puts words and photos in the same space |

Saved as `data/processed/emb_text.npy` (20,000 × 384) and `emb_image.npy` (20,000 × 512, all zeros = no photo).
Every vector has length 1, so cosine similarity is just a dot product.

**Method C score** = 0.5 × text-meaning similarity + 0.5 × photo similarity.

**Why it matters for this dataset.** Only 22% of artifacts have a description and the median text is 5 words,
often just "Jug". TF-IDF (Method A) then cannot tell one jug from another. The photo still can.

**Pre-trained, not trained by us.** Both models were trained by others on huge data (CLIP: 400 million photo–caption
pairs). We use them as "feature extractors". This is called *transfer learning*; training our own would need far more data.

**CPU, not GPU.** The GPU build of PyTorch is a ~3 GB download; on the home connection it would have taken over 2 hours,
while building all vectors on the CPU took about 30 minutes. The result is identical, only slower. Searching later is fast either way.

## Step 2. `calibrate_upload.py`: when is an uploaded photo "in our collection"?

**The problem.** A visitor uploads a photo. The app must decide: "this artifact is in the database" or "not in the
database, here are similar ones". We needed evidence, not a guess (the old value 0.90 was a guess).

**How.** 300 random artifact photos (seed 42) were turned into "visitor-like" copies: cropped, tilted, lighter or darker,
blurred. Then two tests:
1. *In the database*: the copy is compared with all 19,080 photos. Its own artifact should win.
2. *Not in the database*: the own artifact is hidden. The best remaining score shows what a stranger's photo scores.

**Results (quote these):**
- An unchanged museum photo scores 1.00 with itself. A visitor-like copy scores 0.917 (median).
- But the best *other* artifact also scores 0.898 (median), because many artifacts look alike
  (coins, jugs, figurines, sherds photographed on the same grey background).
- The copy's own artifact is the #1 match 70% of the time (top 5: 84%).
- Best threshold alone: 0.91 → accuracy 61.2%.

**Improvement we added: the "clear winner" rule.** Say "found" only if the best score ≥ 0.88 **and** it beats the
2nd-best by at least 0.01. This is the same idea as Lowe's ratio test in SIFT matching (computer vision): a true
match stands out from the others, while look-alikes are all about equally close.
→ accuracy **69.5%** (finds 54% of real artifacts, correctly rejects 85% of unknown ones).
We prefer rejecting (saying "here are similar ones") because a false "found" is the more confusing mistake.

Tables: `results/upload_threshold.csv` (threshold only) and `results/upload_threshold_gap.csv` (threshold + gap).
Settings: `MATCH_THRESHOLD = 0.88`, `MATCH_GAP = 0.01` in `backend/engine/recommender.py`.

**Honest limitation.** The copies are made by a program, not real phone photos in a gallery. Real photos (glass reflections,
other people, angles) will be harder. A future improvement would be testing with 20–30 real phone photos.

## Step 3. Accounts, history and "Recommended for you" (`demo_web.py`, SQLite)

Only Python's standard library: `http.server` for the website and `sqlite3` for the database (`data/app.db`). Nothing to install.

| Table | What it stores |
|---|---|
| `users` | username, a random 16-byte *salt*, and the *hash* of the password (never the password itself) |
| `sessions` | a random token per login; the browser keeps it in an HttpOnly cookie |
| `events` | every view and search, with the time |
| `likes` | which artifacts the visitor liked |

**Passwords:** PBKDF2-SHA256 with 200,000 rounds and a random salt (recommended by NIST SP 800-132). The salt means two people
with the same password get different hashes; the many rounds make guessing slow. Login compares hashes with
`hmac.compare_digest` (takes the same time whether the guess is close or not).

**"Recommended for you"** uses the visitor profile from Week 4: the weighted average of the artifacts the visitor viewed
(weight 1) or liked (weight 3), and newer actions count more (half-life 14 days). With Method C it averages the deep-learning
vectors; with Method B it averages TF-IDF and adds the label bonus. Already-seen artifacts are never recommended.
Re-opening the same artifact within 10 minutes (e.g. switching method) counts as one view.

The page has three tabs: **Explore** (search by words or meaning, search by photo, artifact page with Like button and
Method A/B/C), **Recommended for you** (plus galleries to visit), **My history** (likes and recent activity).

## Step 4. Testing

An automatic test script checked: sign-up rules, duplicate usernames, wrong password, log out / log in, search, artifact
page with A, B and C, likes, history, "For you" with B and C, bad input (returns an error, not a crash), local photos,
photo upload (a cropped, rotated museum photo was correctly found: score 0.962) and meaning search
("a cup for drinking wine" → Wine Glass, Cup, Wine Glass...). Test accounts were deleted afterwards.

## Step 5. Evaluation (`evaluate.py`): you judge, blind

- 30 test artifacts, fixed with seed 42 and saved in `results/eval_testset.json` (so they never change):
  10 Cyprus (4 with a description, because only 4 Cyprus artifacts with a photo have one, + 6 without),
  10 Turkey (5 + 5), 10 other (5 + 5).
- For each, A, B and C give their top 5. These are merged (duplicates shown once), shuffled, and the method names are
  hidden: **302 suggestions** in total (about 10 per artifact; A and C share on average only 1.7 of their 5).
- You click the relevant ones using the rule on the page, then "Save and next".
  Your ticks are saved after each artifact, so you can stop and continue.
- Why blind: if you knew which method suggested an item, you might (without meaning to) favour one. This is standard practice.

**Run it:**
```powershell
cd "C:\Rafay\AII491-Senior Project1\museum-recommender"
.venv\Scripts\Activate.ps1
python backend\evaluation\evaluate.py            # open http://localhost:8001 and judge
python backend\evaluation\evaluate.py --report   # after judging: tables + chart
```
Outputs: `results/evaluation.txt`, `results/eval_per_query.csv`, `results/figures/evaluation.png`.

## Likely questions

**"Why not train your own model?"** 20,000 artifacts, most with 5 words of text, is far too little to train a language or
vision model. Pre-trained models already know what jugs and coins look like; we reuse that knowledge.

**"Why 0.5 text + 0.5 photo?"** It is the simplest fair choice with no tuning on the test set. Tuning it on the same 30
artifacts we evaluate on would be cheating (over-fitting the test). It is listed as future work.

**"Why is photo matching only ~70%?"** Many museum objects genuinely look alike (hundreds of similar coins and jugs), and
CLIP was trained on everyday photos, not museum objects. The clear-winner rule raised accuracy from 61% to 69.5%.

**"Is the login secure?"** For a prototype, yes: salted PBKDF2 hashes, random session tokens, HttpOnly cookies, parameterised
SQL (no SQL injection). For real deployment it would also need HTTPS and rate-limiting of login attempts.

**"Why not FastAPI and React?"** Cut to keep the scope achievable; the standard-library server shows the same features
with nothing to install, and the evaluation is what answers the research question.

---

# Dataset v3 (27 Nov): more Turkish artifacts and deep-learning gap filling

**Why.** Testing showed too many gaps: 78% of artifacts had no description, and Turkish objects were few.

## 1. More museums (`collect_more_museums.py`, `build_dataset_v3.py`)
- Added every Turkey/Cyprus object with a photo from the **V&A** (2,303), **Art Institute of Chicago** (297) and **Walters Art Museum** (116). All three publish open data with no account needed.
- Searched by Turkish place names (Istanbul, Iznik, Bursa, Kütahya, Uşak, Konya, ...) and craft words (kilim, oya, ebru, Karagöz, meerschaum, tombak), taken from the handicraft articles.
- Not used: Smithsonian, Harvard (personal API key needed), Europeana (mostly manuscripts and photos), Turkish museums (no open data), Alamy (copyrighted stock photos), news articles (no records).
- Total stays **20,000** (the professor's range): one undescribed "other country" Cleveland object was removed for each new one. Turkey **4,976** (was 2,472), Cyprus **3,676**, museum descriptions **31%** (was 22%).

## 2. Missing labels (`fill_labels.py`): a trained classifier
- Logistic regression on each artifact's 896 numbers (MiniLM text + CLIP photo). Trained on the artifacts whose label is known, 20% held out for testing.
- Material: **87.8%** held-out accuracy (majority-class baseline 27%); **96.9%** when the model is at least 70% sure. Filled **988 of 1,536** missing materials, only when sure.
- Culture: 73.9% overall, 95.6% when sure; filled 24 of 139.
- Saved in `material_ai` / `culture_ai`. The museum's columns are never changed. The app shows an "AI" badge.

## 3. Missing descriptions (`fill_descriptions.py`): a vision-language model on your RTX 4060
- **Qwen3-VL-2B-Instruct** (2.1 billion parameters) looks at the photo and gets the museum's own labels, and writes 2–3 sentences about what is visible.
- **Experiment:** LoRA fine-tuning on 5,747 real museum descriptions (6.4 M trainable weights = 0.3%, ~65 min) vs the original model (zero-shot), tested on 200 held-out artifacts:
  zero-shot 0.570 meaning similarity vs fine-tuned 0.568 (ROUGE-L 0.148 vs 0.156).
- **Finding to present:** the fine-tuned model started **inventing history** (a porcelain company that does not exist, a town of origin, a noble family's arms), because museum texts are full of facts a photo cannot show. So the **zero-shot** model was used.
- **12,631** descriptions written (0.54 s each). Stored only in `ai_description`, shown in the app in a separate box "AI-generated description ... Not from the museum".

## 4. Method D and the new evaluation
- **Method D** = Method B, but the text also contains the AI description. Comparing D with B answers "did the gap filling help?"
- New blind test set (dataset v3): 30 artifacts, A/B/C/D pooled = **350** suggestions to judge. The judging page shows museum data only.
- Automatic numbers so far: metadata match A 0.553, B 0.667, C 0.616, D 0.733; ms/query 17 / 31 / 12 / 51.
- Photo search re-calibrated on v3: threshold 0.85 + gap 0.02 → **68.0%** accuracy (62.2% with the threshold alone; finds 43%, correctly rejects 93%).

**Likely question: "Isn't AI-written text cheating?"** No: it is kept in its own column, labelled everywhere, not shown on the judging page, and Method D is evaluated separately against B so its effect is measured, not assumed.

---

# 27 Nov (afternoon): 90% accuracy and the React website

## Accuracy (all numbers on HELD-OUT test data; settings chosen on separate validation data)
| What | Before | Now | How |
|---|---|---|---|
| Photo search: right artifact is #1 | 70.7% (CLIP) | **93.0%** | DINOv2 image model (Meta, 2023), built for recognising the same object |
| Photo search: "in our collection?" decision | 69.3% (CLIP rule) | **90.8%** | trained verifier: gradient-boosted trees on DINOv2 + CLIP clues + DINOv2 patch matching ("mutual nearest neighbour" patches, the deep-learning version of SIFT matching), trained on 3,000 artifacts |
| Material label (all test artifacts) | 87.8% | **89.8%** | added DINOv2 features; **96.1%** on the confident predictions that are actually filled in |

Honest notes for the defence: the 90.8% comes from computer-made "visitor" copies, not real gallery photos; the test set was looked at once per design change (3 times), so a new set of real photos would be the fairest final check. Precision@5 for the recommendations still comes only from your blind judging.

Scripts: `photo_match_experiment.py` (CLIP vs DINOv2), `photo_verifier.py` (trained verifier), `fill_labels.py` (labels). Results: `results/photo_match_experiment.txt`, `results/photo_verifier.txt`, `results/label_model.txt`.

## The website (React)
- `frontend/` = React 19 + Vite. Pages: Home (feed with chips: For you, Türkiye, Cyprus, Ottoman, Ceramics...), Search (by words or by meaning), Artifact page (big photo, like, share, official source, description with AI label, "Similar artifacts" list like YouTube's "Up next"), Search by photo (camera button), History and Liked (sign-in only), Contribute, sign in / sign up, light/dark theme, works on phones.
- `backend/server/api_server.py` = the Python API the website talks to (the old `demo_web.py` page is retired in `src/old/`). Visitors no longer see A/B/C/D; the site uses the best method (C for now; change `BEST_METHOD` after your judging).
- Start everything: `.\start_website.ps1` then open http://localhost:8000.

## Contributions with AI verification (`verify_contribution.py`)
A signed-in visitor uploads a photo + details + an **official source link** (required). Six checks, shown live:
1. required details, 2. official source (https, museum/government/university domain), 3. the source page really mentions the title,
4. CLIP: the photo shows a museum object (not a selfie/screenshot/landscape), 5. the trained photo verifier: not already in the collection,
6. CLIP: the stated material fits the photo (warning only).
If nothing fails, the artifact joins the live collection at once (photo + text vectors computed), and shows "Contributed by <name>" if the visitor ticked the box. Tested: a real Met object was accepted; a V&A bowl already in the collection was rejected as a duplicate.
