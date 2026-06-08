# Hybrid Surgical Dataset XAI Pipeline

This repository provides tools for generating a hybrid surgical dataset, training a two-stage model with XAI monitoring, and running inference. It combines **synthetic risk scores** with **real MIMIC-IV patient data** (CXR images, waveforms, clinical notes).

---

## 1. Setup Environment

### Create a virtual environment:

```bash
python3 -m venv venv
```

### Activate the environment:

- **Linux/macOS:**
```bash
source venv/bin/activate
```

- **Windows (cmd):**
```cmd
venv\Scripts\activate
```

- **Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

---

## 2. Install Requirements

```bash
pip install -r requirements.txt
```

`

---

## 3. Generate Hybrid Dataset

Run the dataset generation script:

```bash
python hybrid_data_gen.py
```

**Output:**
- `hybrid_mimic_synthetic_dataset.pkl` (Hybrid dataset)
- Dataset statistics printed in console
- Optional: save a **dataset overview image** using `matplotlib`

---

## 4. Train Model with XAI Monitoring

Run the training script:

```bash
python train_with_xai_hybrid.py
```

**Features:**
- Stage-1: Risk prediction for Mortality, ICU Admission, Complications  
- Stage-2: Offline RL (Conservative Q-Learning)  
- XAI monitoring: modality importance, attention entropy, real vs synthetic analysis  
- Early stopping support  
- Saves model: `hybrid_two_stage_complete_model_xai.pth`  
- Saves XAI reports to `xai_monitoring_hybrid/`  

---

## 5. Run Inference

Run inference on test or new data:

```bash
python inference_with_xai_hybrid.py
```

**Features:**
- Loads trained model
- Computes predictions for Mortality, ICU, Complications
- Generates XAI explanations for inputs
- Outputs a summary table or visualization

---




## 6. Directory Structure (Example)

```
.
├── hybrid_data_gen.py
├── train_with_xai_hybrid.py
├── inference_with_xai_hybrid.py
├── requirements.txt
├── xai_monitoring_hybrid/
├── hybrid_mimic_synthetic_dataset.pkl
└── README.md
```

---

## 8. Notes

- GPU recommended for training (`cuda` enabled in scripts).  
- Make sure real MIMIC-IV data paths are correctly set in `hybrid_data_gen.py` and `train_with_xai_hybrid.py`.  
- Early stopping is enabled to prevent overfitting.  
- XAI monitoring provides interpretable insights for feature importance per modality.

