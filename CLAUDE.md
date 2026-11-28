# Museum Artifact Recommender (AIE 491 Senior Project 1)

Student: Rafay Qureshi, Near East University (AI Engineering). Supervisor meets on Thursdays.
Rafay is learning: explain every step in simple English, one small step at a time.
He must be able to present and defend the work himself, so explain what each change does and why.

## Machine
- Windows laptop (Lenovo LOQ), PowerShell, VS Code. Python 3.15 (very new; some libraries may lack wheels).
- Project folder: `C:\Rafay\AII491-Senior Project1\museum-recommender` (this folder). The `.venv` is inside it.
- Activate: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned ; .venv\Scripts\Activate.ps1`

## What the system does
Visitors search museum artifacts, open an artifact page (real photo, details, link to the museum), and get the top 5 similar artifacts.
Final app (per the official project description): accounts, saved history (searches, views, likes),
a visitor profile that learns interests, "Recommended for you", and gallery suggestions.

## Project layout (since 28 Nov)
- backend/{server,engine,data_pipeline,ai_models,evaluation,legacy}, frontend/src/{lib,components,pages,styles}, docs/, results/logs/. See README.md. Modules import each other flat via .venv\Lib\site-packages\museum_backend.pth (start_website.ps1 recreates it).
- start_website.ps1 (site :8000), start_judging.ps1 (:8001).

## Website (since 27 Nov)
- React 19 + Vite in `frontend/` (portable Node.js in `tools/node`, no system install). Python `backend/server/api_server.py` = JSON API + serves frontend/dist on :8000. Start: `.\start_website.ps1` (`-Dev` for Vite on :5173).
- Visitors see one method (BEST_METHOD in api_server.py, "C" until the blind judging says otherwise). Old stdlib page moved to backend/legacy/demo_web.py.
- Contributions: verify_contribution.py (6 AI checks, official source required), stored in SQLite `contributions` table with vectors; "Contributed by" opt-in.
- Photo search = DINOv2 (emb_dino.npy) + trained verifier data/models/photo_verifier.joblib (90.8% held-out). Label model 89.8% material.

## Data (dataset v3 since 27 Nov; do NOT re-run collectors/build scripts without asking)
- v3 = v2 + V&A 2,303 + Art Institute of Chicago 297 + Walters 116 Turkey/Cyprus objects (`collect_more_museums.py`, `build_dataset_v3.py`); still 20,000. v2 kept as artifacts_v2.csv.
- AI-filled columns (never overwrite museum columns): material_ai/culture_ai (`fill_labels.py`), ai_description (`fill_descriptions.py`, Qwen3-VL-2B zero-shot; LoRA adapter in data/models but NOT used: it hallucinated).
- GPU: PyTorch 2.15 cu132 + torchvision + peft installed in .venv. Method D = B + AI descriptions. MATCH_THRESHOLD 0.85, MATCH_GAP 0.02.
- Eval test set results/eval_testset.json (v3, A/B/C/D, 350 suggestions); old one = eval_testset_v2.json.

### Dataset v2 notes
- `data/processed/artifacts.csv`: 20,000 artifacts. Professor's requirement: all countries, 15–20k, including EVERY Cyprus/Turkey artifact.
  - The Met: 5,678 Cyprus/Turkey objects (no descriptions; text = title + object name + tags). Photos from the Met API (`fetch_met_images.py`; "none" = no photo).
  - Cleveland Museum of Art: 14,322 CC0 3-D objects (258 Cyprus/Turkey; those with descriptions chosen first).
  - Columns: id, museum, title, description, text, culture, material, period, century, type, department, date_label,
    year_start, year_end, culture_raw, material_raw, image_url, museum_url, gallery, focus (Cyprus/Turkey/empty), public_domain.
- `data/processed/artifacts_v1.csv`: the old 2,000-artifact Cleveland-only dataset.
- Only 22% have a description; median text length 5 words. This is a key finding (text-only methods are weak here).

## Methods
- Method A: TF-IDF + cosine similarity on `text` only (`backend/engine/method_a.py`, `backend/engine/recommender.py`).
- Method B: Method A + 0.15 × (shared culture/material/period ÷ 3). Weight to be tuned in the evaluation.
- Visitor profile: weighted average of TF-IDF rows of viewed (1) / liked (3) artifacts, 14-day half-life. `Recommender.for_visitor`.
- Method C (built 27 Nov): 0.5 x MiniLM text-meaning + 0.5 x CLIP ViT-B/32 photo similarity. `backend/ai_models/build_embeddings.py` ->
  data/images/<id>.jpg (19,080 photos), data/processed/emb_text.npy, emb_image.npy. CPU torch (CUDA wheel too slow to download).
- Photo upload: found if best CLIP score >= MATCH_THRESHOLD 0.88 AND beats 2nd best by MATCH_GAP 0.01
  (`backend/ai_models/calibrate_upload.py`: 69.5% accuracy vs 61.2% threshold alone).
- App (`backend/legacy/demo_web.py`, stdlib + SQLite data/app.db): accounts (PBKDF2), views/likes/searches history,
  "Recommended for you" (B or C) + galleries, meaning search, photo search.
- Evaluation: `backend/evaluation/evaluate.py` blind judging page on :8001, test set fixed in results/eval_testset.json (30 artifacts, 302 pooled
  suggestions). RAFAY JUDGES HIMSELF; never fill in judgments. `--report` -> results/evaluation.txt + figures/evaluation.png.
- Plain-English explanations: EXPLAINED.md (weeks 1-2), EXPLAINED_weeks5-6.md (Method C, calibration, accounts, evaluation).

## Code (src/)
download_data.py, week1_sample.py, build_dataset.py (v1), build_dataset_v2.py, fetch_met_images.py, dataset_stats.py (v1),
method_a.py, add_galleries.py (v1 only), recommender.py (engine class), demo_web.py (stdlib web prototype at http://localhost:8000,
with an "Only Cyprus & Turkey" filter and a Method A/B switch).

## Plan
- Week 5 (19–25 Nov): Method C (deep learning) + meaning search.
- Week 6 (26 Nov – 2 Dec): DONE except Rafay's blind judging. FastAPI/React cut.
- Week 7 (3–10 Dec): final report, slides, demo rehearsal. Deadline assumed 10 Dec (to confirm).
