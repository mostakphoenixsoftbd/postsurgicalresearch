"""
Explainable Inference for Hybrid Surgical Risk Prediction
==========================================================
UPDATED for HybridPatientData structure

Provides predictions + comprehensive explanations using:
- Attention visualization
- Feature attribution (Integrated Gradients)
- Clinical explanation reports
- Confidence calibration
- Real vs Synthetic data analysis

Author: @manjara hasin
Date: January 2026
"""

import numpy as np
import pickle
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Import HybridPatientData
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

# Import the base model architecture
from inf_hybrid import (
    TwoStageArchitecture, 
    EHREncoder, BiLSTMTimeSeriesEncoder, VisionTransformerEncoder,
    BERTStyleTextEncoder, TransformerSurgeryEncoder,
    CrossModalAttentionFusion, Stage1_RiskPrediction
)

# Import XAI module (make sure you have xai_explainer.py)
try:
    from xai_explainer import SurgicalXAIExplainer
    XAI_AVAILABLE = True
except ImportError:
    print("⚠ Warning: xai_explainer.py not found. XAI features disabled.")
    XAI_AVAILABLE = False


class ExplainableSurgicalRiskPredictor:
    """
    Explainable inference with XAI features
    UPDATED: Works with HybridPatientData structure
    """
    
    def __init__(self, model_path: str, device: str = 'cpu', enable_xai: bool = True):
        """
        Initialize predictor with XAI capabilities
        
        Args:
            model_path: Path to trained model
            device: 'cpu' or 'cuda'
            enable_xai: Enable explainability features
        """
        self.device = torch.device(device)
        self.enable_xai = enable_xai and XAI_AVAILABLE
        
        print(f"Loading model from: {model_path}")
        print(f"Using device: {self.device}")
        print(f"XAI Enabled: {self.enable_xai}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Initialize model
        self.model = TwoStageArchitecture().to(self.device)
        self.model.load_state_dict(checkpoint['stage1_state_dict'])
        self.model.eval()
        
        # Load Stage-2 policy
        self.model.stage2 = checkpoint['stage2_policy']
        
        # Load scalers
        self.scalers = checkpoint['scalers']
        
        # Initialize XAI explainer if enabled
        if self.enable_xai:
            self.explainer = SurgicalXAIExplainer(
                model=self.model,
                scalers=self.scalers,
                device=str(device)
            )
        else:
            self.explainer = None
        
        # Action names
        self.action_names = ['Standard Care', 'Increased Monitoring', 'ICU Admission']
        
        print("✓ Model loaded successfully!")
        print(f"  Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    
    def preprocess_patient_data(self, patient_data) -> Dict:
        """
        Preprocess patient data - UPDATED for hybrid structure
        
        Args:
            patient_data: Dict or HybridPatientData object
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
        
        # Handle both old and new field names
        image_key = 'real_cxr_features' if 'real_cxr_features' in patient_dict else 'image_data'
        notes_key = 'clinical_notes_embedding' if 'clinical_notes_embedding' in patient_dict else 'clinical_notes'
        
        # Scale each modality
        ehr_scaled = self.scalers['ehr'].transform(
            patient_dict['ehr_data'].reshape(1, -1)
        )
        
        ts_data = patient_dict['time_series']  # (48, 6)
        ts_scaled = self.scalers['timeseries'].transform(ts_data)
        ts_scaled = ts_scaled.reshape(1, 48, 6)
        
        img_scaled = self.scalers['images'].transform(
            patient_dict[image_key].reshape(1, -1)
        )
        notes_scaled = self.scalers['notes'].transform(
            patient_dict[notes_key].reshape(1, -1)
        )
        surg_scaled = self.scalers['surgery'].transform(
            patient_dict['surgery_info'].reshape(1, -1)
        )
        
        # Convert to tensors
        return {
            'ehr': torch.FloatTensor(ehr_scaled).to(self.device),
            'timeseries': torch.FloatTensor(ts_scaled).to(self.device),
            'images': torch.FloatTensor(img_scaled).to(self.device),
            'notes': torch.FloatTensor(notes_scaled).to(self.device),
            'surgery': torch.FloatTensor(surg_scaled).to(self.device)
        }
    
    
    def predict_with_explanation(self, patient_data, 
                                 explain_level: str = 'full',
                                 save_visualizations: bool = False,
                                 viz_path_prefix: Optional[str] = None) -> Dict:
        """
        Make prediction with explanations
        
        Args:
            patient_data: Patient data (dict or HybridPatientData)
            explain_level: 'none', 'basic', or 'full'
            save_visualizations: Whether to save plots
            viz_path_prefix: Prefix for saved files
        """
        # Extract real data flags if available
        has_real_cxr = None
        has_real_waveform = None
        real_clinical_text = None
        
        if hasattr(patient_data, 'real_cxr_path'):
            has_real_cxr = patient_data.real_cxr_path is not None
            has_real_waveform = patient_data.real_waveform_path is not None
            real_clinical_text = patient_data.real_clinical_text[:200] if patient_data.real_clinical_text else None
        
        # Preprocess
        batch = self.preprocess_patient_data(patient_data)
        
        # Stage-1: Risk Prediction
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Extract risk scores
        risk_scores = {
            'mortality': float(outputs['mortality'].cpu().item()),
            'icu': float(outputs['icu'].cpu().item()),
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
        
        # Attention weights
        attention_weights = outputs['attention_weights'].cpu().numpy()
        
        # Base results
        results = {
            'risk_scores': risk_scores,
            'risk_levels': risk_levels,
            'recommended_action': action_recommendation['recommended_action'],
            'action_index': action_recommendation['action_index'],
            'action_confidence': action_recommendation['confidence'],
            'q_values': action_recommendation['q_values'],
            'attention_weights': attention_weights,
            'has_real_cxr': has_real_cxr,
            'has_real_waveform': has_real_waveform,
            'real_clinical_text_preview': real_clinical_text
        }
        
        # Add explanations if enabled
        if self.enable_xai and explain_level != 'none':
            
            # Basic explanations
            if explain_level in ['basic', 'full']:
                # Modality importance
                modality_importance = self.explainer.get_modality_importance(
                    attention_weights[0]
                )
                results['modality_importance'] = modality_importance
                
                # Highlight real data contributions
                if has_real_cxr or has_real_waveform:
                    results['real_data_contribution'] = {
                        'imaging': modality_importance.get('Imaging', 0) if has_real_cxr else 0,
                        'vitals': modality_importance.get('Vitals', 0) if has_real_waveform else 0,
                        'notes': modality_importance.get('Clinical Notes', 0)
                    }
                
                # Prediction confidence
                results['confidence_assessment'] = self.explainer.assess_prediction_confidence(
                    batch, num_mc_samples=20
                )
            
            # Full explanations
            if explain_level == 'full':
                # Determine highest risk for attribution
                highest_risk_task = max(risk_scores.items(), key=lambda x: x[1])[0]
                
                # Feature attribution (Integrated Gradients)
                print("\n  Computing feature attributions...")
                attributions = self.explainer.integrated_gradients(
                    batch, target_output=highest_risk_task, num_steps=30
                )
                results['feature_attributions'] = attributions
                results['attribution_summary'] = self.explainer.summarize_attributions(attributions)
                
                # Top features
                results['top_features'] = self.explainer.get_top_features(attributions, top_k=10)
                
                # Counterfactual analysis (if high risk)
                if risk_scores[highest_risk_task] > 0.5:
                    print("  Computing counterfactual analysis...")
                    results['counterfactual'] = self.explainer.generate_counterfactuals(
                        batch, 
                        target_output=highest_risk_task,
                        desired_outcome=0.3,
                        max_iterations=50
                    )
                
                # Clinical explanation report
                results['clinical_report'] = self.explainer.generate_clinical_report(
                    patient_data=batch,
                    prediction_results=results,
                    attention_weights=attention_weights[0],
                    include_counterfactual=True
                )
            
            # Save visualizations if requested
            if save_visualizations and viz_path_prefix:
                # Attention heatmap
                self.explainer.visualize_attention_weights(
                    attention_weights[0],
                    save_path=f"{viz_path_prefix}_attention.png"
                )
                
                if explain_level == 'full':
                    # Full dashboard
                    self.explainer.create_explanation_dashboard(
                        patient_data=batch,
                        prediction_results=results,
                        attention_weights=attention_weights[0],
                        save_path=f"{viz_path_prefix}_dashboard.png"
                    )
        
        return results
    
    
    def print_enhanced_report(self, results: Dict, patient_id: str = None):
        """
        Print comprehensive report with real data information
        """
        # If full clinical report is available, use it
        if 'clinical_report' in results:
            print("\n" + "="*80)
            if patient_id:
                print(f"PATIENT ID: {patient_id}")
            print("="*80)
            
            # Show real data info first
            if results.get('has_real_cxr') is not None:
                print("\n📁 DATA SOURCES:")
                print("-" * 80)
                cxr = "✓ Real MIMIC-IV CXR" if results['has_real_cxr'] else "○ Synthetic CXR"
                wf = "✓ Real MIMIC-IV Waveform" if results.get('has_real_waveform') else "○ Synthetic Waveform"
                print(f"  Imaging: {cxr}")
                print(f"  Waveform: {wf}")
                print(f"  Clinical Notes: ✓ Real MIMIC-IV Text")
                
                if results.get('real_clinical_text_preview'):
                    print(f"\n  Note Preview: \"{results['real_clinical_text_preview']}...\"")
            
            print("\n" + results['clinical_report'])
        else:
            # Basic report
            print("\n" + "="*80)
            if patient_id:
                print(f"CLINICAL DECISION SUPPORT REPORT - Patient ID: {patient_id}")
            else:
                print("CLINICAL DECISION SUPPORT REPORT (HYBRID)")
            print("="*80)
            
            # Real data info
            if results.get('has_real_cxr') is not None:
                print("\n📁 DATA SOURCES:")
                print("-" * 80)
                cxr = "✓ Real MIMIC-IV" if results['has_real_cxr'] else "○ Synthetic"
                wf = "✓ Real MIMIC-IV" if results.get('has_real_waveform') else "○ Synthetic"
                print(f"  CXR Imaging: {cxr}")
                print(f"  Waveform Data: {wf}")
                print(f"  Clinical Notes: ✓ Real MIMIC-IV")
            
            print("\n📊 RISK ASSESSMENT:")
            print("-" * 80)
            for task, score in results['risk_scores'].items():
                level = results['risk_levels'][task]
                emoji = "🔴" if level == "High" else "🟡" if level == "Medium" else "🟢"
                print(f"  {emoji} {task.replace('_', ' ').title():20s}: {score:.1%} ({level} Risk)")
            
            print("\n💡 RECOMMENDED ACTION:")
            print("-" * 80)
            print(f"  → {results['recommended_action']}")
            print(f"  Confidence: {results['action_confidence']:.3f}")
            
            if 'modality_importance' in results:
                print("\n🔍 MODALITY IMPORTANCE:")
                print("-" * 80)
                for mod, imp in sorted(results['modality_importance'].items(), 
                                      key=lambda x: x[1], reverse=True):
                    bar = "█" * int(imp * 40)
                    
                    # Mark real data modalities
                    marker = ""
                    if 'Imaging' in mod and results.get('has_real_cxr'):
                        marker = " ⭐"
                    elif 'Vitals' in mod and results.get('has_real_waveform'):
                        marker = " ⭐"
                    elif 'Notes' in mod:
                        marker = " ⭐"
                    
                    print(f"  {mod:15s}: {bar} {imp:.1%}{marker}")
                
                if results.get('has_real_cxr') or results.get('has_real_waveform'):
                    print("\n  ⭐ = Real MIMIC-IV data")
            
            # Show real data contribution if available
            if 'real_data_contribution' in results:
                total_real = sum(results['real_data_contribution'].values())
                print(f"\n  Total Real Data Contribution: {total_real:.1%}")
            
            if 'confidence_assessment' in results:
                print("\n📈 PREDICTION CONFIDENCE:")
                print("-" * 80)
                for task, stats in results['confidence_assessment'].items():
                    print(f"  {task.title():15s}: {stats['mean']:.1%} ± {stats['std']:.1%} "
                          f"(95% CI: [{stats['ci_lower']:.1%}, {stats['ci_upper']:.1%}])")
            
            print("\n📊 ACTION Q-VALUES:")
            print("-" * 80)
            for action, q_val in results['q_values'].items():
                marker = "★" if action == results['recommended_action'] else " "
                print(f"  {marker} {action:25s}: {q_val:.4f}")
            
            print("\n" + "="*80)
    
    
    def predict_batch_with_explanations(self, patient_list: List,
                                       explain_level: str = 'basic') -> List[Dict]:
        """Batch prediction with explanations"""
        results = []
        total = len(patient_list)
        
        print(f"\nProcessing {total} patients with {explain_level} explanations...")
        
        for i, patient_data in enumerate(patient_list):
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{total}")
            
            result = self.predict_with_explanation(patient_data, explain_level=explain_level)
            results.append(result)
        
        print(f"✓ Completed {total} predictions")
        return results
    
    
    def compare_predictions(self, patient_data, 
                          ground_truth: Optional[Dict] = None) -> Dict:
        """Compare predictions with ground truth"""
        results = self.predict_with_explanation(patient_data, explain_level='full')
        
        comparison = {
            'predictions': results,
            'ground_truth': ground_truth
        }
        
        if ground_truth:
            comparison['accuracy_analysis'] = {}
            
            # Compare risk predictions
            for task in ['mortality', 'icu', 'complications']:
                if task in ground_truth:
                    pred = results['risk_scores'][task]
                    actual = ground_truth[task]
                    
                    pred_binary = 1 if pred > 0.5 else 0
                    correct = pred_binary == actual
                    
                    comparison['accuracy_analysis'][task] = {
                        'predicted': pred,
                        'predicted_binary': pred_binary,
                        'actual': actual,
                        'correct': correct,
                        'error': abs(pred - actual)
                    }
            
            # Compare action recommendation
            if 'action_taken' in ground_truth:
                recommended_idx = results['action_index']
                actual_idx = ground_truth['action_taken']
                
                comparison['accuracy_analysis']['action'] = {
                    'recommended': self.action_names[recommended_idx],
                    'actual': self.action_names[actual_idx],
                    'correct': recommended_idx == actual_idx
                }
        
        return comparison


def example_explainable_inference():
    """Example: Explainable inference with hybrid data"""
    print("\n" + "="*80)
    print("EXAMPLE: EXPLAINABLE SURGICAL RISK PREDICTION (HYBRID)")
    print("="*80)
    
    # Load predictor with XAI enabled
    predictor = ExplainableSurgicalRiskPredictor(
        model_path='hybrid_two_stage_complete_model.pth',
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        enable_xai=True
    )
    
    # Example patient data
    patient_data = {
        'ehr_data': np.random.randn(30),
        'time_series': np.random.randn(48, 6),
        'real_cxr_features': np.random.randn(128),
        'clinical_notes_embedding': np.random.randn(256),
        'surgery_info': np.random.randn(15)
    }
    
    # Make prediction with FULL explanations
    print("\n🔍 Generating predictions with full explanations...")
    results = predictor.predict_with_explanation(
        patient_data,
        explain_level='full',
        save_visualizations=True,
        viz_path_prefix='hybrid_patient_001'
    )
    
    # Print comprehensive report
    predictor.print_enhanced_report(results, patient_id="HYBRID-PATIENT-001")
    
    return results


def load_real_hybrid_data_and_explain(
    data_path: str = 'hybrid_mimic_synthetic_dataset.pkl',
    model_path: str = 'hybrid_two_stage_complete_model.pth',
    num_patients: int = 3
):
    """
    Load real hybrid dataset and generate explanations
    """
    print("\n" + "="*80)
    print("EXAMPLE: REAL HYBRID PATIENT DATA WITH FULL EXPLANATIONS")
    print("="*80)
    
    # Load predictor
    predictor = ExplainableSurgicalRiskPredictor(
        model_path=model_path,
        enable_xai=True
    )
    
    # Load data
    print(f"\nLoading hybrid patient data from: {data_path}")
    with open(data_path, 'rb') as f:
        patients = pickle.load(f)
    print(f"✓ Loaded {len(patients)} patients")
    
    # Verify data type
    if patients and hasattr(patients[0], 'real_cxr_path'):
        print("✓ Confirmed: HybridPatientData format")
        real_cxr = sum([1 for p in patients if p.real_cxr_path is not None])
        print(f"  Real CXR: {real_cxr}/{len(patients)}")
    
    # Analyze patients
    num_to_analyze = min(num_patients, len(patients))
    print(f"\nGenerating full explanations for {num_to_analyze} patients...\n")
    
    for i in range(num_to_analyze):
        patient = patients[i]
        
        # Get ground truth
        ground_truth = {
            'mortality': patient.outcomes['mortality'],
            'icu': patient.outcomes['icu'],
            'complications': patient.outcomes['complications'],
            'action_taken': patient.action_taken
        }
        
        # Get comparison with ground truth
        comparison = predictor.compare_predictions(patient, ground_truth)
        
        # Print results
        predictor.print_enhanced_report(
            comparison['predictions'],
            patient_id=f"HYBRID-{patient.patient_id}"
        )
        
        # Print accuracy
        print("\n✅ GROUND TRUTH COMPARISON:")
        print("-" * 80)
        if 'accuracy_analysis' in comparison:
            for task, analysis in comparison['accuracy_analysis'].items():
                if task != 'action':
                    status = "✓ Correct" if analysis['correct'] else "✗ Incorrect"
                    print(f"  {task.replace('_', ' ').title():20s}: {status} "
                          f"(Error: {analysis['error']:.1%})")
                else:
                    status = "✓ Correct" if analysis['correct'] else "✗ Incorrect"
                    print(f"  {'Action':20s}: {status}")
        
        print("\n" + "="*80)
        print()


if __name__ == "__main__":
    # Run explainable inference example
    results = example_explainable_inference()
    
    # Uncomment to run with real hybrid data
    # load_real_hybrid_data_and_explain(
    #     'hybrid_mimic_synthetic_dataset.pkl',
    #     'hybrid_two_stage_complete_model.pth',
    #     num_patients=3
    # )