"""
Inference Code for Two-Stage Surgical Risk Prediction Model
============================================================
UPDATED for HybridPatientData structure

Stage-1: Risk Prediction (Mortality, ICU Admission, Complications)
Stage-2: Action Recommendation (Standard Care, Increased Monitoring, ICU Admission)

Author: @manjara hasin
Date: January 2026
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# HYBRID DATA STRUCTURE
@dataclass
class HybridPatientData:
    """Container for hybrid patient data (real + synthetic)"""
    patient_id: int
    real_cxr_path: Optional[str]
    real_cxr_features: np.ndarray
    real_waveform_path: Optional[str]
    real_waveform_data: np.ndarray
    real_clinical_text: str
    ehr_data: np.ndarray
    time_series: np.ndarray
    clinical_notes_embedding: np.ndarray
    surgery_info: np.ndarray
    outcomes: Dict[str, int]
    action_taken: int
    reward: float
    metadata: Dict = None


class EHREncoder(nn.Module):
    def __init__(self, input_dim=30, d_model=512, nhead=16, num_layers=4, dropout=0.1):
        super().__init__()
        self.feature_embedding = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.feature_embedding(x)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = self.layer_norm(x.mean(dim=1))
        return self.output_proj(x)


class BiLSTMTimeSeriesEncoder(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=256, output_dim=512, num_layers=3, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=True, dropout=dropout)
        self.attention_heads = 8
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim * 2, num_heads=self.attention_heads,
                                              dropout=dropout, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.layer_norm(attn_out + lstm_out)
        context = attn_out.mean(dim=1)
        return self.output_proj(context)


class VisionTransformerEncoder(nn.Module):
    def __init__(self, input_dim=128, patch_size=16, d_model=512, nhead=16, num_layers=6, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = input_dim // patch_size
        self.patch_embedding = nn.Linear(patch_size, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_embedding(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = self.layer_norm(x[:, 0])
        return self.output_proj(x)


class BERTStyleTextEncoder(nn.Module):
    def __init__(self, input_dim=256, token_size=16, d_model=512, nhead=16, num_layers=6, dropout=0.1):
        super().__init__()
        self.token_size = token_size
        self.num_tokens = input_dim // token_size
        self.token_embedding = nn.Linear(token_size, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_tokens + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_tokens, self.token_size)
        x = self.token_embedding(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = self.layer_norm(x[:, 0])
        return self.output_proj(x)


class TransformerSurgeryEncoder(nn.Module):
    def __init__(self, input_dim=15, d_model=512, nhead=8, num_layers=3, dropout=0.1):
        super().__init__()
        self.feature_embedding = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.feature_embedding(x)
        x = x + self.pos_embedding
        x = self.transformer(x)
        x = self.layer_norm(x.mean(dim=1))
        return self.output_proj(x)


class CrossModalAttentionFusion(nn.Module):
    def __init__(self, d_model=512, num_modalities=5, num_fusion_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_modalities = num_modalities
        self.fusion_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=d_model, num_heads=16, dropout=dropout, batch_first=True)
            for _ in range(num_fusion_layers)
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_fusion_layers)])
        self.output_proj = nn.Sequential(
            nn.Linear(d_model * num_modalities, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
        )
    
    def forward(self, modality_embeddings):
        x = torch.stack(modality_embeddings, dim=1)
        for fusion_layer, layer_norm in zip(self.fusion_layers, self.layer_norms):
            attn_out, attention_weights = fusion_layer(x, x, x)
            x = layer_norm(x + attn_out)
        x = x.view(x.size(0), -1)
        unified_state = self.output_proj(x)
        return unified_state, attention_weights


class Stage1_RiskPrediction(nn.Module):
    def __init__(self, state_dim=512, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim)
        )
        self.mortality_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.icu_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1), nn.Sigmoid()
        )
        self.complications_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1), nn.Sigmoid()
        )
    
    def forward(self, unified_state):
        shared_features = self.shared(unified_state)
        return {
            'mortality': self.mortality_head(shared_features),
            'icu': self.icu_head(shared_features),
            'complications': self.complications_head(shared_features)
        }


class TwoStageArchitecture(nn.Module):
    def __init__(self):
        super().__init__()
        self.ehr_encoder = EHREncoder(30, 512, 16, 4)
        self.timeseries_encoder = BiLSTMTimeSeriesEncoder(6, 256, 512, 3)
        self.image_encoder = VisionTransformerEncoder(128, 16, 512, 16, 6)
        self.text_encoder = BERTStyleTextEncoder(256, 16, 512, 16, 6)
        self.surgery_encoder = TransformerSurgeryEncoder(15, 512, 8, 3)
        self.fusion = CrossModalAttentionFusion(512, 5, 3)
        self.stage1 = Stage1_RiskPrediction(512, 256)
        self.stage2 = None
    
    def forward(self, batch):
        ehr_emb = self.ehr_encoder(batch['ehr'])
        ts_emb = self.timeseries_encoder(batch['timeseries'])
        img_emb = self.image_encoder(batch['images'])
        text_emb = self.text_encoder(batch['notes'])
        surg_emb = self.surgery_encoder(batch['surgery'])
        unified_state, attention_weights = self.fusion([ehr_emb, ts_emb, img_emb, text_emb, surg_emb])
        risk_predictions = self.stage1(unified_state)
        return {'unified_state': unified_state, 'attention_weights': attention_weights, **risk_predictions}
    
    def get_unified_state(self, batch):
        with torch.no_grad():
            outputs = self.forward(batch)
        return outputs['unified_state'].cpu().numpy()


# ============================================================================
# INFERENCE CLASS - UPDATED FOR HYBRID DATA
# ============================================================================

class SurgicalRiskPredictor:
    """
    Complete inference pipeline for surgical risk prediction and action recommendation.
    UPDATED: Works with HybridPatientData structure
    
    Usage:
        predictor = SurgicalRiskPredictor('hybrid_two_stage_complete_model.pth')
        results = predictor.predict(patient_data)
    """
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        """
        Initialize the predictor with a trained model.
        
        Args:
            model_path: Path to saved model checkpoint
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device)
        print(f"Loading model from: {model_path}")
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Initialize model architecture
        self.model = TwoStageArchitecture().to(self.device)
        self.model.load_state_dict(checkpoint['stage1_state_dict'])
        self.model.eval()
        
        # Load Stage-2 policy
        self.model.stage2 = checkpoint['stage2_policy']
        
        # Load scalers
        self.scalers = checkpoint['scalers']
        
        # Action names
        self.action_names = ['Standard Care', 'Increased Monitoring', 'ICU Admission']
        
        print("✓ Model loaded successfully!")
        print(f"  Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    
    def preprocess_patient_data(self, patient_data: Dict) -> Dict:
        """
        Preprocess patient data - UPDATED for hybrid structure
        
        Args:
            patient_data: Dictionary with keys:
                - 'ehr_data': np.ndarray (30,)
                - 'time_series': np.ndarray (48, 6)
                - 'image_data' OR 'real_cxr_features': np.ndarray (128,)
                - 'clinical_notes' OR 'clinical_notes_embedding': np.ndarray (256,)
                - 'surgery_info': np.ndarray (15,)
        """
        # Handle both old and new field names
        image_key = 'real_cxr_features' if 'real_cxr_features' in patient_data else 'image_data'
        notes_key = 'clinical_notes_embedding' if 'clinical_notes_embedding' in patient_data else 'clinical_notes'
        
        # Scale each modality
        ehr_scaled = self.scalers['ehr'].transform(patient_data['ehr_data'].reshape(1, -1))
        
        ts_data = patient_data['time_series']  # (48, 6)
        ts_scaled = self.scalers['timeseries'].transform(ts_data)  # Scale (48, 6)
        ts_scaled = ts_scaled.reshape(1, 48, 6) 
        
        img_scaled = self.scalers['images'].transform(patient_data[image_key].reshape(1, -1))
        notes_scaled = self.scalers['notes'].transform(patient_data[notes_key].reshape(1, -1))
        surg_scaled = self.scalers['surgery'].transform(patient_data['surgery_info'].reshape(1, -1))
        
        # Convert to tensors
        return {
            'ehr': torch.FloatTensor(ehr_scaled).to(self.device),
            'timeseries': torch.FloatTensor(ts_scaled).to(self.device),
            'images': torch.FloatTensor(img_scaled).to(self.device),
            'notes': torch.FloatTensor(notes_scaled).to(self.device),
            'surgery': torch.FloatTensor(surg_scaled).to(self.device)
        }
    
    
    def predict(self, patient_data: Dict, return_attention: bool = False) -> Dict:
        """
        Make prediction for a single patient
        
        Args:
            patient_data: Patient data dictionary or HybridPatientData object
            return_attention: Whether to return attention weights
        """
        # Convert HybridPatientData to dict if needed
        if hasattr(patient_data, 'ehr_data'):
            patient_dict = {
                'ehr_data': patient_data.ehr_data,
                'time_series': patient_data.time_series,
                'real_cxr_features': patient_data.real_cxr_features,
                'clinical_notes_embedding': patient_data.clinical_notes_embedding,
                'surgery_info': patient_data.surgery_info
            }
        else:
            patient_dict = patient_data
        
        # Preprocess
        batch = self.preprocess_patient_data(patient_dict)
        
        # Stage-1: Risk Prediction
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Extract risk scores
        risk_scores = {
            'mortality': float(outputs['mortality'].cpu().item()),
            'icu_admission': float(outputs['icu'].cpu().item()),
            'complications': float(outputs['complications'].cpu().item())
        }
        
        # Categorize risk levels
        risk_levels = {}
        for task, score in risk_scores.items():
            if score < 0.3:
                risk_levels[task] = 'Low'
            elif score < 0.7:
                risk_levels[task] = 'Medium'
            else:
                risk_levels[task] = 'High'
        
        # Stage-2: Action Recommendation
        unified_state = outputs['unified_state'].cpu().numpy()
        action_recommendation = self.model.stage2.explain_recommendation(unified_state[0])
        
        # Compile results
        results = {
            'risk_scores': risk_scores,
            'risk_levels': risk_levels,
            'recommended_action': action_recommendation['recommended_action'],
            'action_index': action_recommendation['action_index'],
            'action_confidence': action_recommendation['confidence'],
            'q_values': action_recommendation['q_values']
        }
        
        if return_attention:
            results['attention_weights'] = outputs['attention_weights'].cpu().numpy()
        
        return results
    
    
    def predict_batch(self, patient_list: List) -> List[Dict]:
        """
        Make predictions for multiple patients
        
        Args:
            patient_list: List of patient data (dicts or HybridPatientData objects)
        """
        results = []
        for patient_data in patient_list:
            result = self.predict(patient_data)
            results.append(result)
        return results
    
    
    def print_report(self, results: Dict, patient_id: str = None, 
                    show_real_data_info: bool = False,
                    has_real_cxr: bool = None,
                    has_real_waveform: bool = None):
        """
        Print formatted clinical report
        
        Args:
            results: Prediction results
            patient_id: Optional patient ID
            show_real_data_info: Whether to show real vs synthetic data info
            has_real_cxr: Whether patient has real CXR
            has_real_waveform: Whether patient has real waveform
        """
        print("\n" + "="*80)
        if patient_id:
            print(f"CLINICAL DECISION SUPPORT REPORT - Patient ID: {patient_id}")
        else:
            print("CLINICAL DECISION SUPPORT REPORT")
        print("="*80)
        
        # Show real data information if requested
        if show_real_data_info and (has_real_cxr is not None or has_real_waveform is not None):
            print("\n📁 DATA SOURCE:")
            print("-" * 80)
            if has_real_cxr is not None:
                cxr_status = "✓ Real MIMIC-IV CXR" if has_real_cxr else "○ Synthetic CXR"
                print(f"  Imaging: {cxr_status}")
            if has_real_waveform is not None:
                wf_status = "✓ Real MIMIC-IV Waveform" if has_real_waveform else "○ Synthetic Waveform"
                print(f"  Waveform: {wf_status}")
            print(f"  Clinical Notes: ✓ Real MIMIC-IV Text")
        
        print("\n📊 RISK ASSESSMENT:")
        print("-" * 80)
        for task, score in results['risk_scores'].items():
            level = results['risk_levels'][task]
            emoji = "🔴" if level == "High" else "🟡" if level == "Medium" else "🟢"
            print(f"  {emoji} {task.replace('_', ' ').title():20s}: {score:.1%} ({level} Risk)")
        
        print("\n💡 RECOMMENDED ACTION:")
        print("-" * 80)
        print(f"  → {results['recommended_action']}")
        print(f"  Confidence Score: {results['action_confidence']:.3f}")
        
        print("\n📈 ACTION Q-VALUES:")
        print("-" * 80)
        for action, q_val in results['q_values'].items():
            marker = "★" if action == results['recommended_action'] else " "
            print(f"  {marker} {action:25s}: {q_val:.4f}")
        
        print("\n" + "="*80)


def example_inference():
    """Example: Basic inference with hybrid model"""
    print("\n" + "="*80)
    print("EXAMPLE: SURGICAL RISK PREDICTION INFERENCE (HYBRID)")
    print("="*80)
    
    # Load predictor
    predictor = SurgicalRiskPredictor(
        model_path='hybrid_two_stage_complete_model.pth',
        device='cpu'
    )
    
    # Example patient data (random for demonstration)
    patient_data = {
        'ehr_data': np.random.randn(30),
        'time_series': np.random.randn(48, 6),
        'real_cxr_features': np.random.randn(128),  # UPDATED field name
        'clinical_notes_embedding': np.random.randn(256),  # UPDATED field name
        'surgery_info': np.random.randn(15)
    }
    
    # Make prediction
    results = predictor.predict(patient_data, return_attention=False)
    
    # Print formatted report
    predictor.print_report(results, patient_id="HYBRID-PATIENT-001",
                          show_real_data_info=True,
                          has_real_cxr=True,
                          has_real_waveform=True)
    
    return results


def load_and_predict_from_hybrid_file(data_path: str = 'hybrid_mimic_synthetic_dataset.pkl',
                                      model_path: str = 'hybrid_two_stage_complete_model.pth',
                                      num_patients: int = 10):
    """
    Load hybrid dataset and make predictions
    
    Args:
        data_path: Path to hybrid dataset pickle file
        model_path: Path to trained model
        num_patients: Number of patients to predict
    """
    # Load predictor
    predictor = SurgicalRiskPredictor(model_path)
    
    # Load patient data
    print(f"\nLoading hybrid patient data from: {data_path}")
    with open(data_path, 'rb') as f:
        patients = pickle.load(f)
    
    print(f"✓ Loaded {len(patients)} patients")
    
    # Verify data type
    if patients and hasattr(patients[0], 'real_cxr_path'):
        print("✓ Confirmed: HybridPatientData format")
        real_cxr = sum([1 for p in patients if p.real_cxr_path is not None])
        print(f"  Patients with real CXR: {real_cxr}/{len(patients)}")
    
    # Make predictions
    num_to_predict = min(num_patients, len(patients))
    print(f"\nMaking predictions for {num_to_predict} patients...")
    
    for i in range(num_to_predict):
        patient = patients[i]
        
        # Predict (can pass HybridPatientData directly)
        results = predictor.predict(patient)
        
        # Print report with real data information
        predictor.print_report(
            results, 
            patient_id=f"HYBRID-{patient.patient_id}",
            show_real_data_info=True,
            has_real_cxr=(patient.real_cxr_path is not None),
            has_real_waveform=(patient.real_waveform_path is not None)
        )
        
        # Show ground truth comparison
        print("\n  📋 Ground Truth:")
        print(f"    Mortality: {patient.outcomes['mortality']}")
        print(f"    ICU: {patient.outcomes['icu_admission']}")
        print(f"    Complications: {patient.outcomes['complications']}")
        print(f"    Action Taken: {predictor.action_names[patient.action_taken]}")
        
        # Show metadata
        if patient.metadata:
            print(f"\n  ℹ️  Patient Info:")
            print(f"    Age: {patient.metadata.get('age', 'N/A')}")
            print(f"    Severity: {patient.metadata.get('severity_score', 'N/A'):.2f}" if 'severity_score' in patient.metadata else "")
            if 'has_sepsis' in patient.metadata:
                print(f"    Sepsis: {'Yes' if patient.metadata['has_sepsis'] else 'No'}")
        
        print("\n" + "="*80)


def batch_inference_example():
    """Example: Batch inference"""
    print("\n" + "="*80)
    print("EXAMPLE: BATCH INFERENCE (HYBRID)")
    print("="*80)
    
    predictor = SurgicalRiskPredictor('hybrid_two_stage_complete_model.pth')
    
    # Create batch
    num_patients = 5
    patient_list = []
    for i in range(num_patients):
        patient_data = {
            'ehr_data': np.random.randn(30),
            'time_series': np.random.randn(48, 6),
            'real_cxr_features': np.random.randn(128),
            'clinical_notes_embedding': np.random.randn(256),
            'surgery_info': np.random.randn(15)
        }
        patient_list.append(patient_data)
    
    # Batch prediction
    print(f"\nProcessing {num_patients} patients...")
    results_list = predictor.predict_batch(patient_list)
    
    # Print summary
    print("\n" + "="*80)
    print("BATCH RESULTS SUMMARY")
    print("="*80)
    
    for i, results in enumerate(results_list):
        print(f"\nPatient {i+1}:")
        print(f"  Mortality Risk: {results['risk_scores']['mortality']:.1%} ({results['risk_levels']['mortality']})")
        print(f"  Recommended: {results['recommended_action']}")
    
    return results_list


if __name__ == "__main__":
    # Run example inference
    results = example_inference()
    
    # Uncomment to run batch inference
    # batch_results = batch_inference_example()
    
    # Uncomment to load real hybrid data and predict
    # load_and_predict_from_hybrid_file(
    #     'hybrid_mimic_synthetic_dataset.pkl',
    #     'hybrid_two_stage_complete_model.pth',
    #     num_patients=5
    # )