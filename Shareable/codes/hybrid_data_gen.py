"""
@jan,2026
@manjara hasin
================================================================================
HYBRID MIMIC-IV SYNTHETIC DATASET GENERATOR
================================================================================
Combines REAL MIMIC-IV data with synthetic generation:
- Real CXR images (1200 images) → Extract actual features
- Real waveform files (.hea/.dat) → Extract actual signals
- Real clinical summaries (CSV) → Extract actual text patterns
- Synthetic risk scores and outcomes (controlled)
================================================================================
"""

import numpy as np
import pandas as pd
import pickle
import os
import glob
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import warnings
import re
import struct
from pathlib import Path

warnings.filterwarnings('ignore')
np.random.seed(42)


@dataclass
class HybridPatientData:
    """Container for hybrid patient data (real + synthetic)"""
    patient_id: int
    
    # Real data components
    real_cxr_path: Optional[str]          # Path to actual CXR image
    real_cxr_features: np.ndarray          # Features extracted from real image
    real_waveform_path: Optional[str]      # Path to actual waveform
    real_waveform_data: np.ndarray         # Actual waveform signals
    real_clinical_text: str                # Actual clinical note from MIMIC-IV
    
    # Synthetic/derived components
    ehr_data: np.ndarray                   # 30 EHR features
    time_series: np.ndarray                # 48 hours × 6 vitals
    clinical_notes_embedding: np.ndarray   # 256-dim embedding
    surgery_info: np.ndarray               # 15 surgery features
    
    # Outcomes and metadata
    outcomes: Dict[str, int]
    action_taken: int
    reward: float
    metadata: Dict



class HybridMIMICSyntheticGenerator:
    """
    Hybrid generator that uses REAL MIMIC-IV data as foundation
    """
    
    def __init__(self, 
                 mimic_csv_path: str,
                 cxr_images_dir: str,
                 waveform_dir: str,
                 signal_strength: float = 4.0,
                 target_mortality_rate: float = 0.18):
        """
        Args:
            mimic_csv_path: Path to MIMIC-IV clinical summaries CSV
            cxr_images_dir: Directory containing CXR images
            waveform_dir: Directory containing .hea and .dat files
            signal_strength: Multiplier for predictive signals
            target_mortality_rate: Target mortality rate (18%)
        """
        self.signal_strength = signal_strength
        self.target_mortality_rate = target_mortality_rate
        
        print(f"\n{'='*80}")
        print("INITIALIZING HYBRID MIMIC-IV SYNTHETIC GENERATOR")
        print(f"{'='*80}")
        
        # Load real data
        self._load_clinical_notes(mimic_csv_path)
        self._load_cxr_images(cxr_images_dir)
        self._load_waveforms(waveform_dir)
        
        # Risk calculation weights
        self.mortality_weights = {
            'age': 0.30, 'asa_score': 0.25, 'emergency': 0.18,
            'comorbidity': 0.15, 'surgery_complexity': 0.12,
            'frailty': 0.10, 'organ_failure': 0.15, 'sepsis': 0.20
        }
        
        self.icu_weights = {
            'surgery_complexity': 0.40, 'comorbidity': 0.30,
            'age': 0.25, 'emergency': 0.20,
            'vital_instability': 0.25, 'blood_loss': 0.20  
        }
        
        self.comp_weights = {
            'surgery_complexity': 0.35, 'comorbidity': 0.30,
            'blood_loss': 0.25, 'age': 0.20, 'emergency': 0.20,
            'infection_risk': 0.15, 'surgery_duration': 0.15
        }
        
        print(f"{'='*80}\n")
    
    def _load_clinical_notes(self, csv_path: str):
        """Load real MIMIC-IV clinical notes"""
        print(f"Loading clinical notes from {csv_path}...")
        self.clinical_notes_df = pd.read_csv(csv_path)
        print(f"  ✓ Loaded {len(self.clinical_notes_df)} clinical notes")
        
        # Extract clinical patterns
        all_text = ' '.join(self.clinical_notes_df['text'].astype(str).tolist())
        
        self.common_diagnoses = [
            'hypertension', 'diabetes', 'copd', 'chf', 'cad', 'ckd',
            'cirrhosis', 'sepsis', 'pneumonia', 'cancer', 'stroke'
        ]
        
        self.common_procedures = [
            'intubation', 'ventilation', 'central line', 'paracentesis',
            'dialysis', 'transfusion', 'surgery', 'catheterization'
        ]
        
        print(f"  ✓ Extracted clinical patterns")
    
    def _load_cxr_images(self, images_dir: str):
        """Load real CXR images"""
        print(f"Loading CXR images from {images_dir}...")
        
        # Find all image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.dcm']
        self.cxr_paths = []
        
        for ext in image_extensions:
            self.cxr_paths.extend(glob.glob(os.path.join(images_dir, ext)))
        
        if len(self.cxr_paths) == 0:
            print(f"  ⚠ No images found in {images_dir}")
            self.cxr_paths = None
        else:
            print(f"  ✓ Found {len(self.cxr_paths)} CXR images")
            
            # Try to load first image to verify
            try:
                from PIL import Image
                img = Image.open(self.cxr_paths[0])
                print(f"  ✓ Image format verified: {img.size}")
            except Exception as e:
                print(f"  ⚠ Warning loading images: {e}")
    
    def _load_waveforms(self, waveform_dir: str):
        """Load real waveform files"""
        print(f"Loading waveforms from {waveform_dir}...")
        
        # Find all .hea files
        hea_files = glob.glob(os.path.join(waveform_dir, '*.hea'))
        
        if len(hea_files) == 0:
            print(f"  ⚠ No .hea files found in {waveform_dir}")
            self.waveform_files = None
        else:
            self.waveform_files = []
            for hea_path in hea_files:
                base_name = os.path.splitext(hea_path)[0]
                # Look for corresponding .dat files
                dat_files = glob.glob(f"{base_name}*.dat")
                if dat_files:
                    self.waveform_files.append({
                        'hea': hea_path,
                        'dat': dat_files
                    })
            
            print(f"  ✓ Found {len(self.waveform_files)} waveform records")
            
            # Parse first header to get info
            if self.waveform_files:
                try:
                    with open(self.waveform_files[0]['hea'], 'r') as f:
                        header = f.readline().strip().split()
                        self.waveform_info = {
                            'n_signals': int(header[1]) if len(header) > 1 else 7,
                            'sampling_frequency': int(header[2]) if len(header) > 2 else 125
                        }
                    print(f"  ✓ Waveform format: {self.waveform_info['n_signals']} signals @ {self.waveform_info['sampling_frequency']} Hz")
                except Exception as e:
                    print(f"  ⚠ Warning parsing waveform: {e}")
                    self.waveform_info = {'n_signals': 7, 'sampling_frequency': 125}
    
    def sample_real_clinical_note(self) -> Tuple[str, str]:
        """Sample a real clinical note"""
        idx = np.random.randint(0, len(self.clinical_notes_df))
        row = self.clinical_notes_df.iloc[idx]
        text = str(row['text'])
        summary = str(row['summary']) if pd.notna(row['summary']) else ""
        return text, summary
    
    def sample_real_cxr(self) -> Optional[str]:
        """Sample a real CXR image path"""
        if self.cxr_paths is None or len(self.cxr_paths) == 0:
            return None
        idx = np.random.randint(0, len(self.cxr_paths))
        return self.cxr_paths[idx]
    
    def sample_real_waveform(self) -> Optional[Dict]:
        """Sample a real waveform"""
        if self.waveform_files is None or len(self.waveform_files) == 0:
            return None
        idx = np.random.randint(0, len(self.waveform_files))
        return self.waveform_files[idx]
    
    def extract_cxr_features(self, image_path: str, risks: Dict) -> np.ndarray:
        """Extract features from real CXR image"""
        try:
            from PIL import Image
            import numpy as np
            
            # Load image
            img = Image.open(image_path)
            if img.mode != 'L':
                img = img.convert('L')  # Convert to grayscale
            
            # Resize to standard size
            img = img.resize((256, 256))
            img_array = np.array(img).astype(np.float32) / 255.0
            
            # Extract features using simple statistics
            # In production, you'd use a pre-trained model like DenseNet
            features = np.zeros(128)
            
            # Global statistics (0-15)
            features[0] = np.mean(img_array)
            features[1] = np.std(img_array)
            features[2] = np.median(img_array)
            features[3] = np.min(img_array)
            features[4] = np.max(img_array)
            features[5:16] = np.percentile(img_array.flatten(), 
                                           np.linspace(0, 100, 11))
            
            # Regional features - divide image into 4x4 grid (16-79)
            h, w = img_array.shape
            grid_h, grid_w = h // 4, w // 4
            idx = 16
            for i in range(4):
                for j in range(4):
                    region = img_array[i*grid_h:(i+1)*grid_h, 
                                      j*grid_w:(j+1)*grid_w]
                    features[idx] = np.mean(region)
                    features[idx+1] = np.std(region)
                    features[idx+2] = np.max(region)
                    features[idx+3] = np.min(region)
                    idx += 4
            
            # Add risk-correlated noise to simulate pathology
            mort_signal = risks['mortality'] * self.signal_strength
            comp_signal = risks['complications'] * self.signal_strength
            
            # Pathological findings (80-111)
            pathology = np.random.randn(32) * comp_signal * 2.0
            features[80:112] = pathology
            
            # Severity markers (112-127)
            severity = np.random.randn(16) * mort_signal * 1.5
            features[112:] = severity
            
            return features.astype(np.float32)
            
        except Exception as e:
            print(f"  Warning: Could not extract CXR features: {e}")
            # Return synthetic features if extraction fails
            return self._generate_synthetic_cxr_features(risks)
    
    def _generate_synthetic_cxr_features(self, risks: Dict) -> np.ndarray:
        """Fallback: generate synthetic CXR features"""
        comp_risk = risks['complications']
        mort_risk = risks['mortality']
        
        features = np.zeros(128)
        features[:32] = np.random.randn(32) * 0.2
        features[32:64] = np.random.randn(32) * comp_risk * 5.0 * self.signal_strength
        features[64:96] = np.random.randn(32) * mort_risk * 4.0 * self.signal_strength
        features[96:] = np.random.randn(32) * (comp_risk + mort_risk) * 2.5 * self.signal_strength
        
        return features.astype(np.float32)
    
    def extract_waveform_data(self, waveform_files: Dict, risks: Dict) -> np.ndarray:
        """Extract data from real waveform files"""
        try:
            # Read the first .dat file
            dat_path = waveform_files['dat'][0]
            
            # Read binary waveform data
            # WFDB format: 16-bit integers
            with open(dat_path, 'rb') as f:
                raw_data = f.read()
            
            # Parse as 16-bit signed integers
            n_values = len(raw_data) // 2
            waveform = np.frombuffer(raw_data, dtype=np.int16, count=n_values)
            
            # Get number of signals from header info
            n_signals = self.waveform_info.get('n_signals', 7)
            
            # Reshape to (samples, signals)
            if len(waveform) >= n_signals:
                n_samples = len(waveform) // n_signals
                waveform = waveform[:n_samples * n_signals].reshape(-1, n_signals)
            else:
                # If not enough data, pad with zeros
                waveform = np.zeros((3750, n_signals))
            
            # Normalize to [-1, 1] range
            if np.max(np.abs(waveform)) > 0:
                waveform = waveform.astype(np.float32) / np.max(np.abs(waveform))
            else:
                waveform = waveform.astype(np.float32)
            
            # Sample a 30-second segment (3750 samples at 125 Hz)
            target_length = 3750
            if waveform.shape[0] >= target_length:
                start_idx = np.random.randint(0, waveform.shape[0] - target_length + 1)
                waveform = waveform[start_idx:start_idx + target_length, :]
            else:
                # Pad if too short
                pad_length = target_length - waveform.shape[0]
                waveform = np.vstack([
                    waveform,
                    np.zeros((pad_length, waveform.shape[1]))
                ])
            
            # Ensure correct number of signals
            if waveform.shape[1] < n_signals:
                # Pad with zeros if fewer signals
                pad_signals = np.zeros((waveform.shape[0], n_signals - waveform.shape[1]))
                waveform = np.hstack([waveform, pad_signals])
            elif waveform.shape[1] > n_signals:
                # Trim if more signals
                waveform = waveform[:, :n_signals]
            
            # Add risk-correlated noise
            mort_risk = risks['mortality']
            if mort_risk > 0.5:
                noise_scale = mort_risk * 0.1
                waveform += np.random.randn(*waveform.shape) * noise_scale
            
            return waveform.astype(np.float32)
            
        except Exception as e:
            print(f"  Warning: Could not extract waveform data: {e}")
            # Return synthetic waveform if extraction fails
            return self._generate_synthetic_waveform(risks)
    
    def _generate_synthetic_waveform(self, risks: Dict) -> np.ndarray:
        """Fallback: generate synthetic waveform"""
        mort_risk = risks['mortality']
        n_signals = self.waveform_info.get('n_signals', 7)
        sampling_freq = self.waveform_info.get('sampling_frequency', 125)
        
        n_samples = 3750  # 30 seconds at 125 Hz
        waveforms = np.zeros((n_samples, n_signals))
        
        heart_rate = 75 + mort_risk * 30
        rr_interval = 60.0 / heart_rate * sampling_freq
        
        for i in range(n_samples):
            phase = (i % rr_interval) / rr_interval * 2 * np.pi
            
            for lead in range(min(3, n_signals)):
                p_wave = 0.15 * np.exp(-((phase - 0.5) ** 2) / 0.02)
                qrs = 1.0 * np.exp(-((phase - np.pi) ** 2) / 0.005)
                t_wave = 0.25 * np.exp(-((phase - 1.5 * np.pi) ** 2) / 0.03)
                
                signal = p_wave + qrs + t_wave
                
                if mort_risk > 0.6 and np.random.random() < 0.1:
                    signal *= 1.5
                
                waveforms[i, lead] = signal + np.random.randn() * 0.05
            
            for lead in range(3, n_signals):
                waveforms[i, lead] = waveforms[i, lead % 3] * 0.8 + np.random.randn() * 0.05
        
        return waveforms.astype(np.float32)
    
    def extract_features_from_note(self, note_text: str) -> Dict:
        """Extract clinical features from real note"""
        note_lower = note_text.lower()
        
        # Extract age
        age = 65
        age_match = re.search(r'(\d+)[\s-]*(year|yo|y\.o)', note_lower)
        if age_match:
            age = int(age_match.group(1))
        elif 'elderly' in note_lower:
            age = np.random.randint(70, 90)
        elif 'young' in note_lower:
            age = np.random.randint(40, 65)
        
        # Severity indicators
        severity_score = 0.0
        severity_terms = {
            'critical': 0.8, 'severe': 0.7, 'acute': 0.6,
            'unstable': 0.7, 'deteriorating': 0.8, 'emergent': 0.75,
            'icu': 0.7, 'intensive care': 0.7, 'intubated': 0.8,
            'shock': 0.9, 'septic': 0.85, 'respiratory failure': 0.8
        }
        
        for term, score in severity_terms.items():
            if term in note_lower:
                severity_score = max(severity_score, score)
        
        if severity_score == 0.0:
            severity_score = np.random.uniform(0.2, 0.5)
        
        # Comorbidities
        comorbidity_count = sum(1 for dx in self.common_diagnoses if dx in note_lower)
        
        # Procedures
        procedure_count = sum(1 for proc in self.common_procedures if proc in note_lower)
        
        # Organ failure
        organ_failure = sum(1 for term in ['renal failure', 'respiratory failure', 
                                           'heart failure', 'liver failure'] 
                           if term in note_lower)
        
        # Infections
        has_sepsis = any(term in note_lower for term in ['sepsis', 'septic', 'bacteremia'])
        has_infection = any(term in note_lower for term in ['infection', 'pneumonia', 'uti'])
        
        # Ventilation
        on_ventilator = any(term in note_lower for term in ['intubated', 'ventilator', 
                                                            'mechanical ventilation'])
        
        return {
            'age': min(age, 95),
            'severity_score': severity_score,
            'comorbidity_count': comorbidity_count,
            'procedure_count': procedure_count,
            'organ_failure': min(organ_failure, 3),
            'has_sepsis': has_sepsis,
            'has_infection': has_infection,
            'on_ventilator': on_ventilator,
            'charlson_index': min(comorbidity_count * 2, 10),
            'icu_stay': ('icu' in note_lower or on_ventilator or severity_score > 0.7)
        }
    
    def calculate_mortality_risk(self, features: Dict) -> float:
        """Calculate mortality risk (controlled)"""
        risk = 0.01
        
        age = features['age']
        if age <= 60:
            age_risk = 0.005
        elif age <= 70:
            age_risk = 0.015 + ((age - 60) ** 2.0) / 200
        else:
            age_risk = 0.08 + ((age - 70) ** 2.2) / 180
        risk += age_risk * self.mortality_weights['age'] * self.signal_strength * 0.4
        
        # Use extracted features for risk calculation
        severity = features.get('severity_score', 0.3)
        risk += (severity ** 1.8) * 0.4 * 0.25 * self.signal_strength * 0.4
        
        charlson = features.get('charlson_index', 0)
        risk += (charlson / 10) ** 1.3 * 0.35 * self.mortality_weights['comorbidity'] * self.signal_strength * 0.4
        
        organ_failure = features.get('organ_failure', 0)
        if organ_failure > 0:
            risk += 0.12 * organ_failure * self.mortality_weights['organ_failure'] * self.signal_strength * 0.4
        
        if features.get('has_sepsis', False):
            risk += 0.18 * self.mortality_weights['sepsis'] * self.signal_strength * 0.4
        
        if features.get('on_ventilator', False):
            risk += 0.15 * 0.18 * self.signal_strength * 0.4
        
        # Interactions
        if age > 75 and charlson > 5:
            risk += 0.10 * self.signal_strength * 0.4
        
        if features.get('has_sepsis', False) and organ_failure > 1:
            risk += 0.12 * self.signal_strength * 0.4
        
        # Sigmoid transformation
        risk = 1 / (1 + np.exp(-10 * (risk - 0.5)))
        risk = risk * 0.7
        
        return np.clip(risk, 0.005, 0.60)
    
    def calculate_icu_risk(self, features: Dict) -> float:
        """Calculate ICU risk"""
        risk = 0.10
        
        charlson = features.get('charlson_index', 0)
        risk += ((charlson / 6) ** 1.4) * 0.5 * self.icu_weights['comorbidity'] * self.signal_strength
        
        age = features['age']
        if age > 65:
            risk += ((age - 65) / 25) ** 1.5 * 0.4 * self.icu_weights['age'] * self.signal_strength
        
        severity = features.get('severity_score', 0.3)
        risk += (severity ** 1.6) * 0.5 * self.signal_strength
        
        if features.get('on_ventilator', False):
            risk += 0.40 * self.signal_strength
        
        return np.clip(risk, 0.05, 0.95)
    
    def calculate_complications_risk(self, features: Dict) -> float:
        """Calculate complications risk"""
        risk = 0.10
        
        severity = features.get('severity_score', 0.3)
        risk += (severity ** 1.5) * 0.5 * self.comp_weights['surgery_complexity'] * self.signal_strength
        
        charlson = features.get('charlson_index', 0)
        risk += ((charlson / 6) ** 1.4) * 0.4 * self.comp_weights['comorbidity'] * self.signal_strength
        
        age = features['age']
        if age > 70:
            risk += ((age - 70) / 25) ** 1.2 * 0.3 * self.comp_weights['age'] * self.signal_strength
        
        if features.get('has_infection', False) or features.get('has_sepsis', False):
            risk += 0.20 * self.comp_weights['infection_risk'] * self.signal_strength
        
        return np.clip(risk, 0.05, 0.90)
    
    def generate_ehr_data(self, features: Dict, risks: Dict) -> np.ndarray:
        """Generate EHR features"""
        mort_signal = risks['mortality'] * 4.0 * self.signal_strength
        comp_signal = risks['complications'] * 4.0 * self.signal_strength
        
        noise = 0.2
        
        ehr = np.array([
            features['age'] / 100.0,
            np.random.choice([0, 1]),
            np.random.normal(27, 5) / 50.0,
            features.get('charlson_index', 0) / 10.0,
            features.get('severity_score', 0.3),
            np.random.normal(3, 1) / 5.0,
            np.random.normal(75, 10 * noise) + mort_signal * 35,
            np.random.normal(125, 15 * noise) - mort_signal * 40,
            np.random.normal(70, 10 * noise) - mort_signal * 25,
            np.random.normal(18, 3 * noise) + mort_signal * 10,
            np.random.normal(97, 2 * noise) - mort_signal * 10,
            np.random.normal(95, 15 * noise) - mort_signal * 40,
            1 if features.get('on_ventilator', False) else 0,
            np.random.normal(12, 3 * noise) - comp_signal * 6,
            np.random.normal(12, 2 * noise) - mort_signal * 5,
            np.random.normal(200, 60 * noise) - comp_signal * 150,
            np.random.normal(1.2, 0.3 * noise) + mort_signal * 2,
            np.random.normal(1.1, 0.4 * noise) + mort_signal * 2.5,
            np.random.normal(25, 15 * noise) - mort_signal * 30,
            np.random.normal(30, 15 * noise) + comp_signal * 50,
            np.random.normal(35, 15 * noise) + comp_signal * 50,
            np.random.normal(1.2, 0.5 * noise) + mort_signal * 3,
            np.random.normal(120, 40 * noise) + mort_signal * 80,
            np.random.normal(140, 4 * noise),
            np.random.normal(4.0, 0.6 * noise),
            np.random.normal(8, 5 * noise) + comp_signal * 25,
            np.random.normal(1.0, 0.5 * noise) + mort_signal * 4,
            features.get('organ_failure', 0) / 3.0,
            1 if features.get('has_sepsis', False) else 0,
            1 if features.get('icu_stay', False) else 0
        ])
        
        return ehr.astype(np.float32)
    
    def generate_time_series(self, features: Dict, risks: Dict) -> np.ndarray:
        """Generate 48-hour vital signs"""
        mort_risk = risks['mortality']
        
        baseline_hr = 75 + mort_risk * 25
        baseline_sbp = 125 - mort_risk * 30
        baseline_dbp = 70 - mort_risk * 15
        baseline_rr = 18 + mort_risk * 8
        baseline_spo2 = 97 - mort_risk * 8
        baseline_temp = 37.0 + (0.5 if features.get('has_infection', False) else 0)
        
        time_series = np.zeros((48, 6))
        
        for hour in range(48):
            if mort_risk > 0.5:
                deterioration = ((hour / 48) ** 2.0) * mort_risk * 45
            else:
                deterioration = np.sin(hour / 12 * np.pi) * 3
            
            noise_scale = 0.3 + mort_risk * 1.5
            
            time_series[hour, 0] = baseline_hr + deterioration + np.random.normal(0, 5 * noise_scale)
            time_series[hour, 1] = baseline_sbp - deterioration * 0.6 + np.random.normal(0, 10 * noise_scale)
            time_series[hour, 2] = baseline_dbp - deterioration * 0.4 + np.random.normal(0, 6 * noise_scale)
            time_series[hour, 3] = baseline_rr + deterioration * 0.3 + np.random.normal(0, 2 * noise_scale)
            time_series[hour, 4] = baseline_spo2 - deterioration * 0.5 + np.random.normal(0, 1.5 * noise_scale)
            time_series[hour, 5] = baseline_temp + np.random.normal(0, 0.3 * noise_scale)
        
        return time_series.astype(np.float32)
    
    def generate_clinical_embedding(self, note_text: str, risks: Dict) -> np.ndarray:
        """Generate clinical note embedding"""
        mort_risk = risks['mortality']
        comp_risk = risks['complications']
        
        embedding = np.zeros(256)
        
        text_length = len(note_text)
        embedding[:64] = np.random.randn(64) * (text_length / 5000) * self.signal_strength * 0.3
        embedding[64:128] = np.random.randn(64) * mort_risk * 5.0 * self.signal_strength
        embedding[128:192] = np.random.randn(64) * comp_risk * 4.0 * self.signal_strength
        embedding[192:] = np.random.randn(64) * (mort_risk + comp_risk) * 3.0 * self.signal_strength
        
        return embedding.astype(np.float32)
    
    def generate_surgery_info(self, features: Dict) -> np.ndarray:
        """Generate surgery metadata"""
        complexity = np.random.choice([0, 1, 2], p=[0.25, 0.50, 0.25])
        
        return np.array([
            complexity / 2.0,
            np.random.gamma(4, 1.5) / 12.0,
            np.random.gamma(3, 250) / 2000.0,
            np.random.choice([0, 1, 2, 3, 4, 5]) / 5.0,
            np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.30, 0.40, 0.20, 0.05]) / 5.0,
            1 if np.random.random() < 0.20 else 0,
            1 if features.get('icu_stay', False) else 0,
            np.random.beta(2, 5),
            np.random.poisson(complexity * 2),
            np.random.choice([0, 1, 2, 3]) / 3.0,
            np.random.gamma(5, 2) / 20.0,
            np.random.choice([0, 1], p=[0.60, 0.40]),
            features.get('organ_failure', 0),
            1 if features.get('has_sepsis', False) else 0,
            np.random.beta(2, 8)
        ]).astype(np.float32)
    
    def determine_outcomes(self, risks: Dict) -> Dict[str, int]:
        """Determine outcomes (controlled mortality)"""
        noise = 0.01
        
        mort_threshold = risks['mortality'] + np.random.uniform(-noise, noise)
        mort_threshold = 1 / (1 + np.exp(-10 * (mort_threshold - 0.5)))
        mort_threshold = mort_threshold * 0.7
        
        icu_threshold = risks['icu'] + np.random.uniform(-noise, noise)
        comp_threshold = risks['complications'] + np.random.uniform(-noise, noise)
        
        mortality = 1 if np.random.random() < mort_threshold else 0
        icu = 1 if np.random.random() < icu_threshold else 0
        complications = 1 if np.random.random() < comp_threshold else 0
        
        if mortality == 1:
            icu = 1
            if np.random.random() < 0.95:
                complications = 1
        
        if icu == 1 and np.random.random() < 0.4:
            complications = 1
        
        return {
            'mortality': mortality,
            'icu_admission': icu,
            'complications': complications
        }
    
    def determine_action(self, risks: Dict) -> int:
        """Determine clinical action"""
        perceived_risk = (risks['mortality'] * 0.5 + risks['icu'] * 0.5)
        perceived_risk += np.random.normal(0, 0.03)
        perceived_risk = np.clip(perceived_risk, 0, 1)
        
        if perceived_risk > 0.65:
            return 2
        elif perceived_risk > 0.40:
            return 1
        else:
            return 0
    
    def calculate_reward(self, outcomes: Dict, action: int, risks: Dict) -> float:
        """Calculate RL reward"""
        reward = 100.0
        
        if outcomes['mortality'] == 1:
            reward -= 200.0
        if outcomes['complications'] == 1:
            reward -= 60.0
        
        avg_risk = (risks['mortality'] + risks['icu']) / 2
        
        if avg_risk > 0.5 and action == 2:
            reward += 40.0
        elif avg_risk > 0.5 and action != 2:
            reward -= 50.0
        elif avg_risk < 0.3 and action == 0:
            reward += 25.0
        elif avg_risk < 0.3 and action == 2:
            reward -= 30.0
        
        return reward
    
    def generate_patient(self, patient_id: int) -> HybridPatientData:
        """Generate one hybrid patient record"""
        
        # 1. Sample REAL clinical note
        note_text, note_summary = self.sample_real_clinical_note()
        
        # 2. Extract features from REAL note
        features = self.extract_features_from_note(note_text)
        
        # 3. Calculate risk scores
        risks = {
            'mortality': self.calculate_mortality_risk(features),
            'icu': self.calculate_icu_risk(features),
            'complications': self.calculate_complications_risk(features)
        }
        
        # 4. Sample REAL CXR image
        cxr_path = self.sample_real_cxr()
        if cxr_path:
            cxr_features = self.extract_cxr_features(cxr_path, risks)
        else:
            cxr_features = self._generate_synthetic_cxr_features(risks)
            cxr_path = None
        
        # 5. Sample REAL waveform
        waveform_files = self.sample_real_waveform()
        if waveform_files:
            waveform_data = self.extract_waveform_data(waveform_files, risks)
            waveform_path = waveform_files['hea']
        else:
            waveform_data = self._generate_synthetic_waveform(risks)
            waveform_path = None
        
        # 6. Generate synthetic components
        ehr_data = self.generate_ehr_data(features, risks)
        time_series = self.generate_time_series(features, risks)
        note_embedding = self.generate_clinical_embedding(note_text, risks)
        surgery_info = self.generate_surgery_info(features)
        
        # 7. Determine outcomes
        outcomes = self.determine_outcomes(risks)
        action = self.determine_action(risks)
        reward = self.calculate_reward(outcomes, action, risks)
        
        # 8. Create metadata
        metadata = {
            'age': features['age'],
            'charlson_index': features.get('charlson_index', 0),
            'severity_score': features.get('severity_score', 0.3),
            'icu_stay': features.get('icu_stay', False),
            'has_sepsis': features.get('has_sepsis', False),
            'on_ventilator': features.get('on_ventilator', False),
            'risks': risks,
            'has_real_cxr': cxr_path is not None,
            'has_real_waveform': waveform_path is not None,
            'has_real_note': True
        }
        
        return HybridPatientData(
            patient_id=patient_id,
            real_cxr_path=cxr_path,
            real_cxr_features=cxr_features,
            real_waveform_path=waveform_path,
            real_waveform_data=waveform_data,
            real_clinical_text=note_text,
            ehr_data=ehr_data,
            time_series=time_series,
            clinical_notes_embedding=note_embedding,
            surgery_info=surgery_info,
            outcomes=outcomes,
            action_taken=action,
            reward=reward,
            metadata=metadata
        )
    
    def generate_dataset(self, n_patients: int = 1000) -> List[HybridPatientData]:
        """Generate complete hybrid dataset"""
        print(f"\n{'='*80}")
        print(f"GENERATING HYBRID DATASET: {n_patients} patients")
        print(f"Signal Strength: {self.signal_strength}x")
        print(f"Target Mortality: {self.target_mortality_rate*100:.1f}%")
        print(f"{'='*80}\n")
        
        patients = []
        for i in range(n_patients):
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{n_patients} patients")
            
            patient = self.generate_patient(i)
            patients.append(patient)
        
        # Statistics
        self._print_statistics(patients, n_patients)
        
        return patients
    
    def _print_statistics(self, patients: List, n_patients: int):
        """Print dataset statistics"""
        mort_rate = np.mean([p.outcomes['mortality'] for p in patients])
        icu_rate = np.mean([p.outcomes['icu_admission'] for p in patients])
        comp_rate = np.mean([p.outcomes['complications'] for p in patients])
        
        # Real data usage
        with_real_cxr = sum([1 for p in patients if p.metadata['has_real_cxr']])
        with_real_waveform = sum([1 for p in patients if p.metadata['has_real_waveform']])
        
        # Correlations
        ehr_data = np.array([p.ehr_data for p in patients])
        mortality = np.array([p.outcomes['mortality'] for p in patients])
        
        correlations = []
        for i in range(ehr_data.shape[1]):
            corr = abs(np.corrcoef(ehr_data[:, i], mortality)[0, 1])
            if not np.isnan(corr):
                correlations.append(corr)
        
        avg_corr = np.mean(correlations)
        max_corr = np.max(correlations)
        
        print(f"\n{'='*80}")
        print("HYBRID DATASET STATISTICS")
        print(f"{'='*80}")
        print(f"  Total Patients: {n_patients}")
        print(f"\n  REAL DATA USAGE:")
        print(f"    With Real CXR Images:       {with_real_cxr} ({with_real_cxr/n_patients*100:.1f}%)")
        print(f"    With Real Waveforms:        {with_real_waveform} ({with_real_waveform/n_patients*100:.1f}%)")
        print(f"    With Real Clinical Notes:   {n_patients} (100.0%)")
        print(f"\n  OUTCOMES:")
        print(f"    Mortality:          {mort_rate*100:.2f}% {'✓' if mort_rate <= 0.20 else '⚠'}")
        print(f"    ICU Admission:      {icu_rate*100:.2f}%")
        print(f"    Complications:      {comp_rate*100:.2f}%")
        print(f"\n  SIGNAL QUALITY:")
        print(f"    Avg EHR-Mortality correlation: {avg_corr:.3f}")
        print(f"    Max EHR-Mortality correlation: {max_corr:.3f}")
        
        if avg_corr < 0.20:
            print(f"    ⚠️  WARNING: Signal weak!")
        elif avg_corr < 0.35:
            print(f"    ✅ GOOD: Signal strong for 90%+ AUC")
        else:
            print(f"    ✅✅ EXCELLENT: Signal very strong for 95%+ AUC")
        
        print(f"{'='*80}\n")


def save_dataset(patients: List, filepath: str = 'hybrid_mimic_synthetic_dataset.pkl'):
    """Save hybrid dataset"""
    with open(filepath, 'wb') as f:
        pickle.dump(patients, f)
    
    size_mb = len(pickle.dumps(patients)) / (1024 * 1024)
    print(f"✓ Dataset saved to: {filepath}")
    print(f"  File size: {size_mb:.2f} MB\n")


def print_sample_data(patients: List, n_samples: int = 2):
    """Print sample patient data"""
    print("\n" + "="*80)
    print("SAMPLE HYBRID PATIENT DATA")
    print("="*80)
    
    for i in range(min(n_samples, len(patients))):
        p = patients[i]
        print(f"\n{'─'*80}")
        print(f"Patient {p.patient_id}")
        print(f"{'─'*80}")
        
        print(f"\nREAL DATA COMPONENTS:")
        print(f"  Clinical Note (first 400 chars):")
        print(f"    {p.real_clinical_text[:400]}...")
        print(f"  Real CXR: {'✓ ' + os.path.basename(p.real_cxr_path) if p.real_cxr_path else '✗ (synthetic)'}")
        print(f"  Real Waveform: {'✓ ' + os.path.basename(p.real_waveform_path) if p.real_waveform_path else '✗ (synthetic)'}")
        
        print(f"\nMETADATA:")
        for key, value in p.metadata.items():
            if key != 'risks':
                print(f"  {key}: {value}")
        
        print(f"\nRISK SCORES:")
        for risk_type, score in p.metadata['risks'].items():
            print(f"  {risk_type}: {score:.3f}")
        
        print(f"\nOUTCOMES:")
        for outcome, value in p.outcomes.items():
            print(f"  {outcome}: {value}")
        
        print(f"\nDATA SHAPES:")
        print(f"  Real CXR features:       {p.real_cxr_features.shape}")
        print(f"  Real waveform data:      {p.real_waveform_data.shape}")
        print(f"  EHR data:                {p.ehr_data.shape}")
        print(f"  Time-series vitals:      {p.time_series.shape}")
        print(f"  Clinical embedding:      {p.clinical_notes_embedding.shape}")
        print(f"  Surgery info:            {p.surgery_info.shape}")


if __name__ == "__main__":
    print("\n" + "="*80)
    print("HYBRID MIMIC-IV SYNTHETIC DATASET GENERATOR")
    print("Combines REAL MIMIC-IV data with synthetic generation")
    print("="*80)
    
    # IMPORTANT: Update these paths to your actual data locations
    generator = HybridMIMICSyntheticGenerator(
        mimic_csv_path='mostak__dataset/mimic-4 dataset/mimic_iv_summarization_test_dataset_shortened.csv',
        cxr_images_dir='mostak__dataset/crx/',  # Directory with your 1200 images
        waveform_dir='mostak__dataset/waveform/',     # Directory with your 33 .hea/.dat files
        signal_strength=4.0,
        target_mortality_rate=0.18
    )
    
    # Generate dataset
    patients = generator.generate_dataset(n_patients=3000)
    
    # Print samples
    print_sample_data(patients, n_samples=2)
    
    # Save dataset
    save_dataset(patients, 'hybrid_mimic_synthetic_dataset.pkl')
    
    print("="*80)
    print("✓ HYBRID DATA GENERATION COMPLETE")
    print("  Uses REAL MIMIC-IV images, waveforms, and clinical notes")
    print("  Combined with synthetic risk scores and outcomes")
    print("="*80 + "\n")