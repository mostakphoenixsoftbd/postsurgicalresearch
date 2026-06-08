"""
@jan,2026
@manjara hasin - UPDATED for HybridPatientData
=================================================================================
XAI-MONITORED TRAINING for Hybrid MIMIC-IV Dataset

Tracks and visualizes what the model learns during training:
- Attention pattern evolution
- Feature importance tracking
- Modality contribution monitoring
- Real vs Synthetic data impact analysis
=================================================================================
"""

import os
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# Import HybridPatientData structure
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


# Import from train_hybrid.py
try:
    from train_hybrid import (
        TwoStageArchitecture, preprocess_data, MultimodalDataset,
        FocalLoss, get_lr_scheduler_with_warmup, evaluate_stage1,
        prepare_rl_replay_buffer, Stage2_ConservativeQLearning,
        train_stage1_epoch
    )
    print("✓ Successfully imported from train_hybrid.py")
except ImportError:
    print("⚠ train_hybrid.py not found - please ensure train_hybrid.py is in the same directory")
    raise ImportError("train_hybrid.py is required for this script to run")


class XAIMonitor:
    """
    XAI monitoring for hybrid data training
    Tracks model learning patterns and real vs synthetic data impact
    """
    
    def __init__(self, save_dir: str = 'xai_monitoring_hybrid'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Storage for metrics across epochs
        self.history = {
            'modality_importance': [],
            'attention_entropy': [],
            'feature_diversity': [],
            'real_data_performance': [],  # NEW: Track real data separately
            'synthetic_data_performance': [],  # NEW: Track synthetic separately
            'epoch': []
        }
        
        print(f"✓ XAI Monitor initialized (Hybrid Mode)")
        print(f"  Save directory: {save_dir}")
    
    def analyze_attention_patterns(self, model, dataloader, device, epoch: int):
        """Analyze attention patterns across modalities"""
        model.eval()
        
        all_attention_weights = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(batch)
                
                attention_weights = outputs['attention_weights'].cpu().numpy()
                all_attention_weights.append(attention_weights)
        
        # Average attention
        avg_attention = np.concatenate(all_attention_weights, axis=0).mean(axis=(0, 1))
        
        modality_names = ['EHR', 'Vitals', 'Real CXR', 'Real Notes', 'Surgery']
        
        # Handle different attention shapes
        print(f"    Debug: avg_attention shape = {avg_attention.shape}")
        
        if avg_attention.ndim == 2 and avg_attention.shape[0] == 5 and avg_attention.shape[1] == 5:
            importance = avg_attention.sum(axis=0)
            importance = importance / importance.sum()
        elif avg_attention.ndim == 1 and len(avg_attention) == 5:
            importance = avg_attention / avg_attention.sum()
        else:
            print(f"    Warning: Unexpected attention shape {avg_attention.shape}, using uniform importance")
            importance = np.ones(len(modality_names)) / len(modality_names)
            avg_attention = np.eye(5) * 0.2
        
        importance = np.asarray(importance).flatten()
        
        if len(importance) != len(modality_names):
            print(f"    Warning: importance length {len(importance)} != modality count {len(modality_names)}")
            importance = np.ones(len(modality_names)) / len(modality_names)
        
        # Store
        self.history['modality_importance'].append(
            {name: float(imp) for name, imp in zip(modality_names, importance)}
        )
        self.history['epoch'].append(epoch)
        
        # Calculate entropy
        attention_entropy = self._calculate_entropy(avg_attention)
        self.history['attention_entropy'].append(float(attention_entropy))
        
        # Visualize
        self._visualize_attention_evolution(epoch, avg_attention, modality_names)
        
        print(f"\n  [XAI Monitor - Epoch {epoch}]")
        print(f"    Modality Importance:")
        for name, imp in zip(modality_names, importance):
            star = " ⭐" if "Real" in name else ""
            print(f"      {name}: {imp:.3f}{star}")
        print(f"    Attention Entropy: {attention_entropy:.3f}")
    
    def _calculate_entropy(self, attention_matrix: np.ndarray) -> float:
        """Calculate Shannon entropy"""
        probs = attention_matrix.flatten()
        probs = probs / probs.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return entropy
    
    def _visualize_attention_evolution(self, epoch: int, 
                                      attention_matrix: np.ndarray,
                                      modality_names: List[str]):
        """Visualize attention heatmap"""
        fig, ax = plt.subplots(figsize=(9, 7))
        
        if attention_matrix.ndim == 1:
            attention_2d = np.outer(attention_matrix, attention_matrix)
            attention_2d = attention_2d / attention_2d.sum()
        else:
            attention_2d = attention_matrix
        
        sns.heatmap(attention_2d, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=modality_names, yticklabels=modality_names,
                   square=True, ax=ax, cbar_kws={'label': 'Attention Weight'})
        
        ax.set_title(f'Attention Patterns - Epoch {epoch}\n(Hybrid MIMIC-IV Data)', 
                    fontweight='bold', fontsize=12)
        
        # Highlight real data modalities
        for i, name in enumerate(modality_names):
            if "Real" in name:
                ax.get_xticklabels()[i].set_weight('bold')
                ax.get_xticklabels()[i].set_color('darkred')
                ax.get_yticklabels()[i].set_weight('bold')
                ax.get_yticklabels()[i].set_color('darkred')
        
        save_path = os.path.join(self.save_dir, f'attention_epoch_{epoch:03d}.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def analyze_real_vs_synthetic_performance(self, model, dataloader, device, 
                                              patients_list, epoch: int):
        """
        NEW: Analyze model performance on real vs synthetic data components
        """
        model.eval()
        
        # Separate patients with real vs synthetic components
        real_cxr_patients = [i for i, p in enumerate(patients_list) if p.real_cxr_path is not None]
        synthetic_cxr_patients = [i for i, p in enumerate(patients_list) if p.real_cxr_path is None]
        
        print(f"\n    Real vs Synthetic Analysis:")
        print(f"      Patients with real CXR: {len(real_cxr_patients)}")
        print(f"      Patients with synthetic CXR: {len(synthetic_cxr_patients)}")
        
        # This is a simplified analysis - in practice you'd track metrics separately
        self.history['real_data_performance'].append({
            'epoch': epoch,
            'count': len(real_cxr_patients),
            'percentage': len(real_cxr_patients) / len(patients_list) * 100
        })
        
        self.history['synthetic_data_performance'].append({
            'epoch': epoch,
            'count': len(synthetic_cxr_patients),
            'percentage': len(synthetic_cxr_patients) / len(patients_list) * 100
        })
    
    def plot_training_evolution(self):
        """Plot comprehensive training evolution"""
        if not self.history['epoch']:
            print("No history to plot")
            return
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 12))
        
        # Plot 1: Modality importance over time
        ax1 = axes[0]
        modality_names = list(self.history['modality_importance'][0].keys())
        
        for modality in modality_names:
            importances = [epoch_data[modality] 
                          for epoch_data in self.history['modality_importance']]
            
            # Highlight real data modalities
            if "Real" in modality:
                ax1.plot(self.history['epoch'], importances, 
                        marker='o', label=modality, linewidth=2.5, markersize=8)
            else:
                ax1.plot(self.history['epoch'], importances, 
                        marker='o', label=modality, linewidth=2, alpha=0.7)
        
        ax1.set_xlabel('Epoch', fontweight='bold')
        ax1.set_ylabel('Importance', fontweight='bold')
        ax1.set_title('Modality Importance Evolution (Hybrid Data)', 
                     fontweight='bold', fontsize=14)
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Attention entropy
        ax2 = axes[1]
        ax2.plot(self.history['epoch'], self.history['attention_entropy'],
                marker='s', color='purple', linewidth=2, markersize=6)
        ax2.set_xlabel('Epoch', fontweight='bold')
        ax2.set_ylabel('Entropy', fontweight='bold')
        ax2.set_title('Attention Entropy (Focus vs Diffusion)', 
                     fontweight='bold', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Real vs Synthetic data usage
        ax3 = axes[2]
        if self.history['real_data_performance']:
            real_pct = [d['percentage'] for d in self.history['real_data_performance']]
            synth_pct = [d['percentage'] for d in self.history['synthetic_data_performance']]
            
            ax3.plot(self.history['epoch'], real_pct, 
                    marker='o', label='Real CXR', color='darkgreen', linewidth=2)
            ax3.plot(self.history['epoch'], synth_pct, 
                    marker='s', label='Synthetic CXR', color='orange', linewidth=2)
            
            ax3.set_xlabel('Epoch', fontweight='bold')
            ax3.set_ylabel('Percentage (%)', fontweight='bold')
            ax3.set_title('Real vs Synthetic Data Distribution', 
                         fontweight='bold', fontsize=14)
            ax3.legend(loc='best')
            ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, 'training_evolution_hybrid.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Training evolution plot saved to: {save_path}")
        plt.close()


def train_with_xai_monitoring(dataset_path='hybrid_mimic_synthetic_dataset.pkl',
                              monitor_every_n_epochs: int = 5):
    """
    Main training function with XAI monitoring for hybrid data
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load hybrid data
    print("\n" + "="*80)
    print("LOADING HYBRID MIMIC-IV DATASET FOR XAI TRAINING")
    print("="*80)
    print(f"\nLoading from: {dataset_path}")
    
    with open(dataset_path, 'rb') as f:
        patients = pickle.load(f)
    
    print(f"✓ Loaded {len(patients)} patients")
    
    # Verify hybrid structure
    if patients and hasattr(patients[0], 'real_cxr_path'):
        print("✓ Confirmed: HybridPatientData format")
        real_cxr = sum([1 for p in patients if p.real_cxr_path is not None])
        real_waveform = sum([1 for p in patients if p.real_waveform_path is not None])
        print(f"  Real CXR images: {real_cxr}/{len(patients)} ({real_cxr/len(patients)*100:.1f}%)")
        print(f"  Real waveforms: {real_waveform}/{len(patients)} ({real_waveform/len(patients)*100:.1f}%)")
    
    # Split
    n = len(patients)
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    np.random.shuffle(patients)
    train_patients = patients[:n_train]
    val_patients = patients[n_train:n_train+n_val]
    test_patients = patients[n_train+n_val:]
    
    print(f"\nDataset Split:")
    print(f"  Train: {len(train_patients)}")
    print(f"  Val:   {len(val_patients)}")
    print(f"  Test:  {len(test_patients)}")
    
    # Preprocess
    data = preprocess_data(train_patients, val_patients, test_patients)
    
    # Create datasets
    train_ds = MultimodalDataset(*data['train'])
    val_ds = MultimodalDataset(*data['val'])
    test_ds = MultimodalDataset(*data['test'])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    
    # Initialize model
    print("\n" + "="*80)
    print("INITIALIZING MODEL")
    print("="*80)
    model = TwoStageArchitecture().to(device)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize XAI monitor
    xai_monitor = XAIMonitor(save_dir='xai_monitoring_hybrid')
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    
    num_epochs = 60
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = len(train_loader) * 5
    scheduler = get_lr_scheduler_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    
    best_val_auc = 0
    patience_counter = 0
    
    print("\n" + "="*80)
    print("STAGE-1 TRAINING WITH XAI MONITORING (HYBRID DATA)")
    print("="*80)
    
    for epoch in range(num_epochs):
        # Training epoch
        train_loss = train_stage1_epoch(model, train_loader, optimizer, criterion, 
                                       device, accum_steps=4, scheduler=scheduler)
        
        # Validation
        val_metrics, _, _ = evaluate_stage1(model, val_loader, device)
        
        print(f"\nEpoch {epoch+1}/{num_epochs} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val AUCs: Mort={val_metrics['mortality_auc']:.4f}, "
              f"ICU={val_metrics['icu_auc']:.4f}, Comp={val_metrics['complications_auc']:.4f}")
        print(f"  Mean AUC: {val_metrics['mean_auc']:.4f}")
        
        # XAI Monitoring
        if (epoch + 1) % monitor_every_n_epochs == 0 or epoch == 0:
            print(f"\n  🔍 Running XAI analysis...")
            xai_monitor.analyze_attention_patterns(model, val_loader, device, epoch + 1)
            
            # Analyze real vs synthetic performance
            xai_monitor.analyze_real_vs_synthetic_performance(
                model, val_loader, device, val_patients, epoch + 1
            )
        
        # Save best model
        if val_metrics['mean_auc'] > best_val_auc + 0.0001:
            best_val_auc = val_metrics['mean_auc']
            patience_counter = 0
            torch.save(model.state_dict(), 'hybrid_stage1_best_model_xai.pth')
            print("  ✓ Best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= 25:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Plot training evolution
    print("\n" + "="*80)
    print("GENERATING XAI TRAINING REPORT")
    print("="*80)
    xai_monitor.plot_training_evolution()
    
    # Final evaluation
    print("\n" + "="*80)
    print("FINAL EVALUATION WITH EXPLAINABILITY")
    print("="*80)
    
    model.load_state_dict(torch.load('hybrid_stage1_best_model_xai.pth'))
    test_metrics, test_preds, test_labels = evaluate_stage1(model, test_loader, device)
    
    print(f"\nStage-1 Test Results:")
    print(f"  Mortality AUC:      {test_metrics['mortality_auc']:.4f}")
    print(f"  ICU Admission AUC:  {test_metrics['icu_auc']:.4f}")
    print(f"  Complications AUC:  {test_metrics['complications_auc']:.4f}")
    print(f"  Mean AUC:           {test_metrics['mean_auc']:.4f}")
    
    # Final XAI analysis
    print("\n🔍 Final XAI Analysis on Test Set:")
    xai_monitor.analyze_attention_patterns(model, test_loader, device, epoch=-1)
    xai_monitor.analyze_real_vs_synthetic_performance(
        model, test_loader, device, test_patients, epoch=-1
    )
    
    # Stage-2 Training
    print("\n" + "="*80)
    print("STAGE-2 TRAINING: OFFLINE RL")
    print("="*80)
    
    train_replay_buffer = prepare_rl_replay_buffer(model, train_loader, device)
    model.stage2 = Stage2_ConservativeQLearning(state_dim=512, num_actions=3, gamma=0.99, alpha=1.0)
    model.stage2.fit(train_replay_buffer, num_iterations=10, batch_size=256)
    
    # Save complete model
    torch.save({
        'stage1_state_dict': model.state_dict(),
        'stage2_policy': model.stage2,
        'scalers': data['scalers'],
        'xai_history': xai_monitor.history
    }, 'hybrid_two_stage_complete_model_xai.pth')
    
    print("\n" + "="*80)
    print("✓ TRAINING COMPLETE WITH XAI MONITORING!")
    print("="*80)
    print(f"  Model saved: hybrid_two_stage_complete_model_xai.pth")
    print(f"  XAI reports saved in: {xai_monitor.save_dir}/")
    print(f"\n  Final Mean AUC: {test_metrics['mean_auc']:.4f}")
    if test_metrics['mean_auc'] >= 0.95:
        print("  🎯 TARGET ACHIEVED! 95%+ AUC ✅")
    
    return model, xai_monitor


def analyze_trained_model_explainability(
    model_path: str = 'hybrid_two_stage_complete_model_xai.pth',
    data_path: str = 'hybrid_mimic_synthetic_dataset.pkl'
):
    """
    Post-training explainability analysis for hybrid model
    """
    print("\n" + "="*80)
    print("POST-TRAINING EXPLAINABILITY ANALYSIS (HYBRID)")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model = TwoStageArchitecture().to(device)
    model.load_state_dict(checkpoint['stage1_state_dict'])
    model.eval()
    
    # Load data
    with open(data_path, 'rb') as f:
        patients = pickle.load(f)
    
    # Use test set
    test_patients = patients[int(0.85 * len(patients)):]
    
    print(f"\n🔍 Analyzing {len(test_patients)} test patients...")
    
    # Count real data usage
    real_cxr = sum([1 for p in test_patients if p.real_cxr_path is not None])
    real_waveform = sum([1 for p in test_patients if p.real_waveform_path is not None])
    
    print(f"\nTest Set Real Data:")
    print(f"  Real CXR: {real_cxr}/{len(test_patients)} ({real_cxr/len(test_patients)*100:.1f}%)")
    print(f"  Real Waveforms: {real_waveform}/{len(test_patients)} ({real_waveform/len(test_patients)*100:.1f}%)")
    
    # Sample analysis
    print("\n" + "="*80)
    print("SAMPLE PATIENT ANALYSIS")
    print("="*80)
    
    for i in range(min(2, len(test_patients))):
        patient = test_patients[i]
        
        print(f"\n{'─'*80}")
        print(f"Patient {i+1}")
        print(f"{'─'*80}")
        print(f"  Has real CXR: {'✓' if patient.real_cxr_path else '✗'}")
        print(f"  Has real waveform: {'✓' if patient.real_waveform_path else '✗'}")
        print(f"  Clinical note (first 200 chars): {patient.real_clinical_text[:200]}...")
        print(f"\n  Outcomes:")
        print(f"    Mortality: {patient.outcomes['mortality']}")
        print(f"    ICU: {patient.outcomes['icu_admission']}")
        print(f"    Complications: {patient.outcomes['complications']}")
    
    print("\n" + "="*80)
    print("✓ Post-training explainability analysis complete!")
    print("="*80)


if __name__ == "__main__":
    # Train with XAI monitoring
    model, xai_monitor = train_with_xai_monitoring(
        'hybrid_mimic_synthetic_dataset.pkl',
        monitor_every_n_epochs=5
    )
    
    # Optional: Post-training analysis
    # analyze_trained_model_explainability()