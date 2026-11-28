# Museum Explorer: Museum Artifact Recommender (AIE 491 Senior Project 1)

Rafay Qureshi · Near East University · Artificial Intelligence Engineering

Open a museum artifact and the system shows its **Top 5 similar artifacts**. 20,000 artifacts from five museums
(The Met, Cleveland Museum of Art, V&A, Art Institute of Chicago, Walters Art Museum), including every
Turkish and Cypriot object in their open data, plus AI-verified community contributions.

## Tech stack

| Part | Built with |
|---|---|
| **Frontend** | React 19 + React Router, built with Vite; plain CSS (light/dark themes); lucide-react icons. Portable Node.js 26 in `tools/node` (nothing installed system-wide) |
| **Backend** | Python 3.15; a JSON API on Python's built-in `http.server` (no framework needed); pandas, NumPy, scikit-learn |
| **Database** | **SQLite** (`data/app.db`): users, sessions, history, likes, contributions. The artifact collection itself is a CSV file + NumPy vector files |
| **AI models** | TF-IDF (Methods A, B, D); all-MiniLM-L6-v2 text embeddings + CLIP ViT-B/32 image embeddings (Method C, meaning search); DINOv2 + a trained gradient-boosted verifier (photo search, 90.8%); logistic regression (missing labels); Qwen3-VL-2B (AI descriptions); PyTorch 2.15 (CUDA build, RTX 4060) |

## Start

```powershell
.\start_website.ps1      # website + API on http://localhost:8000   (-Dev adds React live reload on :5173)
.\start_judging.ps1      # blind judging page on http://localhost:8001
.\.venv\Scripts\python.exe backend\evaluation\evaluate.py --report   # results after judging
```

## Folders

```
museum-recommender/
├── backend/                      Python
│   ├── server/                   the website's API
│   │   ├── api_server.py           JSON API + serves the built React site (port 8000)
│   │   ├── photo_search.py         search by photo (DINOv2 + trained verifier)
│   │   └── verify_contribution.py  the 6 AI checks for contributions
│   ├── engine/                   the recommender
│   │   ├── recommender.py          Methods A, B, C, D, meaning search, visitor profile
│   │   └── method_a.py             Week 3 TF-IDF prototype
│   ├── data_pipeline/            building the dataset (v1 → v2 → v3)
│   │   ├── download_data.py, week1_sample.py, build_dataset.py, dataset_stats.py
│   │   ├── build_dataset_v2.py, fetch_met_images.py, add_galleries.py
│   │   └── collect_more_museums.py, build_dataset_v3.py
│   ├── ai_models/                deep learning
│   │   ├── build_embeddings.py     MiniLM + CLIP vectors, photo download
│   │   ├── fill_labels.py          classifier for missing culture/material
│   │   ├── fill_descriptions.py    Qwen3-VL: LoRA fine-tune vs zero-shot test, AI descriptions
│   │   ├── describe_artifact.py    AI description for one contributed artifact
│   │   ├── photo_match_experiment.py, photo_verifier.py, calibrate_upload.py
│   ├── evaluation/
│   │   └── evaluate.py             blind judging page (port 8001) + --report
│   └── legacy/
│       └── demo_web.py             the first stdlib web page (retired)
├── frontend/                     React website
│   ├── index.html, vite.config.js, package.json
│   ├── src/
│   │   ├── main.jsx, App.jsx
│   │   ├── lib/                    api.js (calls to the API), auth.jsx (sign-in state, live count)
│   │   ├── components/ui.jsx       header, search box, cards, sign-in and display-name dialogs
│   │   ├── pages/                  Home, Search, Artifact, Photo, Library (History, Liked), Contribute
│   │   └── styles/styles.css
│   └── dist/                       the built website (npm run build)
├── data/
│   ├── app.db                    SQLite database (users, sessions, events, likes, contributions)
│   ├── processed/                artifacts.csv (v3), artifacts_v1/v2.csv, emb_text/emb_image/emb_dino.npy, ai_descriptions.csv
│   ├── images/                   one photo per artifact (+ contrib-<n>.jpg for contributions)
│   ├── models/                   photo_verifier.joblib, qwen3vl-museum-lora (experiment, not used)
│   ├── raw/, samples/            downloaded museum files and Week 1 samples
├── results/                      evaluation, calibration and model reports, figures/, screenshots/, logs/,
│                                 Final_Presentation_Museum_Recommender.pptx, eval_judgments.csv (your judging)
├── docs/                         EXPLAINED.md, EXPLAINED_weeks5-6.md (plain-English explanations)
├── tools/node/                   portable Node.js
├── start_website.ps1, start_judging.ps1, requirements.txt, CLAUDE.md, README.md
```

## Getting the data (not in this repository)

Large or private files are left out of Git (see `.gitignore`). To rebuild them on a new computer:

```powershell
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
# CUDA build of PyTorch (optional, for the GPU): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe backend\data_pipeline\download_data.py         # raw museum CSVs -> data/raw/
.\.venv\Scripts\python.exe backend\ai_models\build_embeddings.py          # photos -> data/images/, vectors -> data/processed/*.npy
.\.venv\Scripts\python.exe backend\ai_models\photo_match_experiment.py    # DINOv2 vectors (emb_dino.npy)
.\.venv\Scripts\python.exe backend\ai_models\photo_verifier.py            # data/models/photo_verifier.joblib
```

`data/processed/artifacts.csv` (dataset v3, with the AI-filled columns) is included, so the steps above only
recreate photos, vectors and models. `data/app.db` (user accounts) is created empty on first start.
Portable Node.js: unzip Node.js LTS into `tools/node`, then `.\start_website.ps1` installs and builds the frontend.

How Python finds the modules across folders: `start_website.ps1` writes one small file,
`.venv\Lib\site-packages\museum_backend.pth`, that lists the `backend` sub-folders, so
`from recommender import Recommender` works from every script.

All random steps use `SEED = 42`.
