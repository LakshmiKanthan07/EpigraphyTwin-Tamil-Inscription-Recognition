# 🏛️ EpigraphyTwin — Ancient Tamil Inscription Digital Twin Portal

<div align="center">

![AI + AR/VR + Digital Twin](https://img.shields.io/badge/AI%20%2B%20AR%2FVR%20%2B%20Digital%20Twin-8th%20Century%20Tamil%20Inscriptions-f59e0b?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B3-ee4c2c?style=for-the-badge&logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi)
![Three.js](https://img.shields.io/badge/Three.js-3D%20Digital%20Twin-black?style=for-the-badge&logo=three.js)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

**A comprehensive AI-powered platform for the digitization, recognition, and immersive AR/VR visualization of 8th-century ancient Tamil stone inscriptions.**

[🌐 Open Web Portal](#-quick-start) · [🤖 AI Pipeline](#-ai-pipeline) · [🏗️ Architecture](#-system-architecture) · [📚 References](#-research-references)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [AI Pipeline](#-ai-pipeline)
- [Training the Model](#-training-the-model)
- [Web Portal](#-web-portal)
- [API Reference](#-api-reference)
- [AR/VR Integration](#-arvr-integration)
- [Research References](#-research-references)

---

## 🎯 Overview

**EpigraphyTwin** is a research-grade Digital Twin platform designed to preserve, analyze, and present ancient Tamil stone inscriptions from the 8th century CE (Pallava/Early Chola period). The system integrates four core technology layers:

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Digitization** | SfM Photogrammetry + LiDAR | 3D geometric capture of physical inscriptions |
| **AI Recognition** | EfficientNet-B3 + DPB + NLP | End-to-end character recognition & translation |
| **Digital Twin** | Three.js + FastAPI | Live digital replica with metadata & conservation data |
| **AR/VR** | WebXR + Three.js | Immersive on-site AR and remote VR exploration |

This project is grounded in **15 peer-reviewed research papers (2021–2026)** covering heritage digitization, deep learning OCR, Digital Twin frameworks, and immersive heritage experiences.

---

## ✨ Key Features

- 🧠 **AI-Powered Character Recognition** — EfficientNet-B3 model fine-tuned on 8th-century Tamil character dataset (27 classes)
- 🔬 **Multi-Method Image Denoising** — Gaussian, Bilateral, and Non-Local Means (NLM) filtering for stone surface enhancement
- 📦 **Interactive 3D Digital Twin** — Real-time WebGL 3D viewer with OrbitControls, mesh wireframe overlay, and procedural stone texture
- 🔄 **5-Stage Animated AI Pipeline** — Visual walkthrough of the complete OCR pipeline from image to translation
- 🌐 **FastAPI REST Backend** — Upload any inscription image and receive structured AI analysis via HTTP
- 📜 **27-Class Tamil Character Gallery** — Displays all recognized Tamil character classes from the Kaggle dataset
- 🎨 **Premium Dark-mode UI** — Glassmorphic design with animated orbs, gradient text, and micro-interactions
- 📊 **Training Visualization** — Saves loss/accuracy plots and metrics JSON after every training run

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    EPIGRAPHY TWIN SYSTEM                        │
├──────────────────┬───────────────────┬───────────────┬──────────┤
│  DIGITIZATION    │   AI RECOGNITION  │ DIGITAL TWIN  │  AR/VR  │
│                  │                   │     HUB       │         │
│  • SfM           │  • Denoising      │               │         │
│    Photogrammetry│    (NLM/Bilateral)│  • 3D Model   │  • WebXR│
│                  │                   │    Repo       │         │
│  • Terrestrial   │  • DPB Character  │  • Metadata   │  • VR   │
│    LiDAR         │    Localization   │    & Text     │    Remote│
│                  │                   │               │         │
│  • High-Res      │  • EfficientNet   │  • Conservation│  • AR   │
│    Imaging       │    Recognition    │    Status     │    On-site│
│                  │                   │               │         │
│  • Output:       │  • N-gram NLP     │  • Historical │  • 3D   │
│    .gltf model   │    Segmentation   │    Context    │    Overlay│
│                  │                   │               │         │
│                  │  • Neural MT      │               │         │
│                  │    Translation    │               │         │
└──────────────────┴───────────────────┴───────────────┴──────────┘
```

### Data Flow

```
Stone Inscription Image
        │
        ▼
┌───────────────┐     ┌─────────────────┐     ┌──────────────────┐
│ preprocess.py │────►│ recognition.py  │────►│   main.py API    │
│               │     │                 │     │                  │
│ • NLM Denoise │     │ • DPB Localize  │     │ POST /analyze/   │
│ • Bilateral   │     │ • EfficientNet  │     │                  │
│ • Threshold   │     │   Inference     │     │ Returns:         │
│ • Morphology  │     │ • N-gram Seg.   │     │ • Tamil text     │
└───────────────┘     │ • Translation   │     │ • Translation    │
                      └─────────────────┘     │ • Char count     │
                                              └──────────────────┘
                                                       │
                                                       ▼
                                              ┌──────────────────┐
                                              │  index.html      │
                                              │  (Three.js UI)   │
                                              │                  │
                                              │ • 3D Twin Viewer │
                                              │ • Pipeline Anim. │
                                              │ • Translation    │
                                              └──────────────────┘
```

---

## 📁 Project Structure

```
📦 reseach/image/
├── 🌐 index.html              # Main web portal (multi-section SPA)
├── 🎨 styles.css              # Complete design system (dark glassmorphic UI)
├── ⚡ app.js                   # Three.js 3D viewer + API integration + UI logic
│
├── 🐍 main.py                 # FastAPI REST server (POST /analyze/)
├── 🔬 preprocess.py           # Multi-method image denoising pipeline
├── 🤖 recognition.py          # PyTorch inference engine (EfficientNet-B3)
├── 🏋️ train_model.py          # Improved model training script
│
├── 📊 tamil_inscription_model.pth   # Trained PyTorch model weights (~44 MB)
├── 📈 training_plot.png             # Loss/Accuracy curves (auto-generated)
├── 📋 training_metrics.json         # Per-epoch metrics JSON (auto-generated)
│
└── 🗂️ data/                   # Not in the repo — download from Kaggle (see Dataset)
    ├── images_categorised/   # 27 class folders, 0 … 26
    ├── augmented_images/     # 27 class folders, 0 … 26
    ├── Modern characters/    # Modern reference Tamil characters
    └── Tamil Inscription Character Dataset/   # Folders named by Tamil letter
```

---

## 📂 Dataset

**Kaggle: 8th Century Tamil Inscriptions**

| Property | Value |
|----------|-------|
| Source | [Kaggle — siddharthadevanv/8th-century-tamil-inscriptions](https://www.kaggle.com/datasets/siddharthadevanv/8th-century-tamil-inscriptions) |
| Period | 8th Century CE (Pallava / Early Chola) |
| Script | Grantha-Tamil |
| Classes | 27 unique Tamil character classes (0–26) |
| Folders used | `data/images_categorised/` (155 images) and `data/augmented_images/` (1,697) from Kaggle, plus `data/Modern characters/` and `data/Tamil Inscription Character Dataset/` (folders named by Tamil letter, mapped onto the same 27 classes) |
| Split | Stratified 80/20 train/validation |
| Format | Image folders, one folder per class |

### Character Classes (Index → Tamil)

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|----|----|----|----|
| அ | ஆ | இ | ஈ | உ | ஊ | எ | ஏ | ஐ | ஒ | ஓ  | ஔ  | க  | ங  |

| 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 |
|----|----|----|----|----|----|----|----|----|----|----|----|----|
| ச  | ஞ  | ட  | ண  | த  | ந  | ப  | ம  | ய  | ர  | ல  | வ  | ழ  |

---

## ⚙️ Installation

### Prerequisites

- Python 3.9+
- Any modern web browser (Chrome, Edge, Firefox)
- *(Optional)* NVIDIA GPU + CUDA for faster training

### Step 1 — Install Python Dependencies

```powershell
pip install fastapi uvicorn opencv-python numpy torch torchvision pillow matplotlib
```

### Step 2 — Download the Dataset

1. Go to [Kaggle Dataset](https://www.kaggle.com/datasets/siddharthadevanv/8th-century-tamil-inscriptions)
2. Download and unzip into the project directory
3. Put the folders under `data/` so that `data/images_categorised/` and `data/augmented_images/` exist (the other two folders are optional)

### Step 3 — Train the Model

```powershell
python train_model.py
```

This will:
- Load **all images** from both `images_categorised/` and `augmented_images/`
- Train an **EfficientNet-B3** model for 50 epochs
- Save the best model to `tamil_inscription_model.pth`
- Generate `training_plot.png` and `training_metrics.json`

---

## 🚀 Quick Start

### 1. Start the AI Backend

```powershell
# Run using the Python module flag (recommended on Windows)
python -m uvicorn main:app --reload
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
[Recognition] Successfully loaded trained PyTorch model from 'tamil_inscription_model.pth'
INFO:     Application startup complete.
```

### 2. Open the Web Portal

Open `index.html` in your browser:

```
d:\Priyan\Priyan\reseach\image\index.html
```

> **Tip:** For best results, use a local HTTP server. You can use VS Code Live Server extension or Python's built-in server:
> ```powershell
> python -m http.server 5500
> # Then open: http://localhost:5500
> ```

---

## 🤖 AI Pipeline

The system runs a **5-stage end-to-end pipeline** for inscription analysis:

```
Stage 1 ─► Stage 2 ─────► Stage 3 ──────────► Stage 4 ──────────► Stage 5
  Image      Multi-Method     DPB Character       EfficientNet        N-gram NLP
Acquisition    Denoising       Localization        Recognition       + Translation
  (LiDAR)   (NLM/Gaussian/   (SignaryNet)         (GHTNet-style)   (Word Segment
              Bilateral)                                             + Neural MT)
```

### Stage Details

| Stage | Module | Method | Reference |
|-------|--------|--------|-----------|
| 1. Acquisition | External | SfM + LiDAR | Balasubramani (2026), Yuadi et al. (2026) |
| 2. Denoising | `preprocess.py` | NLM + Bilateral + Morphology | Jayanthi & Maheswari (2024) |
| 3. Localization | `recognition.py` | Dynamic Profiling Bound (DPB) | Ezhilarasi & Maheswari (2025) |
| 4. Recognition | `recognition.py` | EfficientNet-B3 (fine-tuned) | Murugan & Visalakshi (2025) |
| 5. NLP | `recognition.py` | N-gram Naive Bayes + Neural MT | Sandeep et al. (2025) |

---

## 🏋️ Training the Model

### Improved Training Script (`train_model.py`)

Current training configuration (`CONFIG` in `train_model.py`):

| Setting | Value |
|---------|-------|
| **Architecture** | EfficientNet-B3 (ImageNet weights), backbone frozen first, then unfrozen with a lower learning rate |
| **Image size** | 224×224 |
| **Epochs** | 50 |
| **Data** | All four folders above, 80/20 stratified split, class-balanced sampler |
| **Augmentation** | Random crop, flip, affine, ColorJitter, GaussianBlur, RandomErasing, MixUp and CutMix |
| **Optimizer** | AdamW with weight decay 5e-3 |
| **LR schedule** | Cosine annealing with warm restarts |
| **Loss** | CrossEntropy with label smoothing 0.1 |
| **Checkpoint** | Best validation accuracy, saved to `tamil_inscription_model.pth` |
| **Logs** | `training_metrics.json` and `training_plot.png` |

### Run Training

```powershell
python train_model.py
```

### Results

From `training_metrics.json` (latest 50-epoch run):

| Metric | Value |
|---|---|
| Best validation accuracy | **85.4%** (epoch 40) |
| Final validation accuracy | 84.3% |
| Final training accuracy | 65.2% (lower than validation because MixUp/CutMix make training batches harder) |

![Training curves](training_plot.png)

---

## 🌐 Web Portal

The web portal (`index.html`) is a fully responsive, multi-section single-page application.

### Sections

| Section | Description |
|---------|-------------|
| **Hero** | Animated 3D stone preview, project stats (27 classes, 310+ images), CTA buttons |
| **Digital Twin** | Full interactive 3D viewer with OrbitControls, wireframe toggle, conservation status bars, live translation panel |
| **AI Pipeline** | 5-stage animated pipeline with file upload, live API call, and results display |
| **Gallery** | 27 Tamil character class cards with modern Tamil glyphs |
| **Architecture** | 4 architecture layer cards referencing the research papers |

### UI Features

- 🎨 Dark glassmorphic design with animated background orbs
- 🖱️ Drag-to-rotate, scroll-to-zoom 3D stone model
- 📤 Drag-and-drop image upload to test AI engine
- ✅ Live API status indicator (auto-polls every 8 seconds)
- 📜 Sticky navbar with scroll-aware active link tracking

---

## 📡 API Reference

The FastAPI backend exposes the following endpoints:

### `GET /`
Health check.
```json
{ "message": "Digital Twin AI Engine is Running" }
```

### `POST /analyze/`
Upload an inscription image and receive recognition results.

**Request:** `multipart/form-data`
```
file: <image file (jpg/png)>
```

**Response:**
```json
{
  "status": "success",
  "metadata": {
    "characters_detected": 3,
    "original_filename": "inscription.jpg"
  },
  "results": {
    "tamil_text": "ஸ்வஸ்தி ஸ்ரீ கொப்பரகேசரிவன்மற்கு",
    "english_translation": "Prosperity and fortune! Inscription from 8th Century King Parakesarivarman."
  }
}
```

**Test the API via Swagger UI:**  
Open `http://127.0.0.1:8000/docs` in your browser.

---

## 🥽 AR/VR Integration

The platform is designed to extend into full AR and VR experiences:

### Current (Web-based 3D Digital Twin)
- Three.js WebGL renderer with `OrbitControls`
- Procedural photogrammetry-style stone texture
- Wireframe mesh overlay (Digital Twin aesthetic)

### Planned Extensions

| Mode | Technology | Description |
|------|-----------|-------------|
| **WebXR VR** | WebXR Device API + A-Frame | Immersive remote exploration in VR headsets |
| **Mobile AR** | AR.js / 8thwall | Point smartphone at real stone — overlay recognized text |
| **Metaverse** | Unity3D + Blockchain | Authenticated digital twin in shared virtual heritage space |

---

## 📚 Research References

This project is built upon the following peer-reviewed works:

| # | Author(s) | Year | Contribution to This Project |
|---|-----------|------|------------------------------|
| 1 | Hajirasouli et al. | 2021 | VR-based heritage digitization framework |
| 2 | Gabel et al. | 2022 | Immersive Inscribed Spaces — AR/VR for written artefacts |
| 3 | Dang et al. | 2023 | Digital Twin applications for cultural heritage |
| 4 | Murugan & Visalakshi | 2024 | Tamil inscription recognition (Detect-Recognize-Label) |
| 5 | Jayanthi & Maheswari | 2024 | 34-method preprocessing comparison for stone inscriptions |
| 6 | Yuadi et al. | 2026 | SfM photogrammetry + multi-method denoising |
| 7 | Sandeep et al. | 2025 | Word segmentation of ancient Tamil inscription text |
| 8 | Ezhilarasi & Uma Maheswari | 2025 | DPB localization + SignaryNet recognition |
| 9 | Nunes et al. | 2025 | Mixed reality for cultural exhibits (VR + AR framework) |
| 10 | Guo et al. | 2025 | Digital twin models for architectural heritage conservation |
| 11 | Zhang et al. | 2025 | AI + VR + Metaverse + Digital Twin + Blockchain for heritage |
| 12 | Murugan & Visalakshi | 2025 | **GHTNet** — GAN-augmented hybrid Transformer for Tamil OCR |
| 13 | Asobayire et al. | 2026 | VR design guidance for heritage sites |
| 14 | Balasubramani | 2026 | Terrestrial LiDAR for built heritage documentation |
| 15 | CN S. | 2026 | Character-level Tamil epigraph recognition via semantic segmentation |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **AI Framework** | PyTorch + TorchVision |
| **Model Architecture** | EfficientNet-B3 (Transfer Learning) |
| **Image Processing** | OpenCV (cv2) |
| **REST API** | FastAPI + Uvicorn |
| **3D Rendering** | Three.js r128 + OrbitControls |
| **Web Fonts** | Google Fonts (Outfit + Inter + Noto Sans Tamil) |
| **Icons** | Lucide Icons |
| **Frontend** | Vanilla HTML5 + CSS3 + JavaScript (ES2022) |

---

## 📄 License

This project is licensed under the **MIT License**.  
Free to use for academic, research, and educational purposes.

---

<div align="center">

**EpigraphyTwin** — *Preserving Ancient Tamil Heritage Through Modern AI*

Built with ❤️ for Heritage Science Research · 2026

</div>
