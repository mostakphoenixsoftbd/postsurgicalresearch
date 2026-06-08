"""
Explainable AI (XAI) Module for Surgical Risk Prediction
=========================================================
Provides comprehensive explanations for model predictions using:
- SHAP (SHapley Additive exPlanations)
- Integrated Gradients
- Attention Visualization
- Clinical Explanation Reports
- Counterfactual Analysis

Author: @manjara hasin
Date: January 2026
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class SurgicalXAIExplainer:

    
    def __init__(self, model, scalers: Dict, device: str = 'cpu'):
        """
        Initialize the XAI explainer.
        
        Args:
            model: Trained TwoStageArchitecture model
            scalers: Dictionary of fitted scalers from preprocessing
            device: 'cpu' or 'cuda'
        """
        self.model = model
        self.scalers = scalers
        self.device = torch.device(device)
        self.model.eval()
        
        # Feature names for each modality
        self.feature_names = {
            'ehr': [f'EHR_Feature_{i+1}' for i in range(30)],
            'vitals': ['Heart_Rate', 'Blood_Pressure', 'Temperature', 
                      'SpO2', 'Respiratory_Rate', 'Glucose'],
            'image': [f'Image_Feature_{i+1}' for i in range(128)],
            'notes': [f'Clinical_Note_{i+1}' for i in range(256)],
            'surgery': [f'Surgery_Feature_{i+1}' for i in range(15)]
        }
        
        # Risk categories
        self.risk_categories = {
            'low': (0.0, 0.3),
            'medium': (0.3, 0.7),
            'high': (0.7, 1.0)
        }
        
        print("✓ XAI Explainer initialized")
        print(f"  Device: {self.device}")
        print(f"  Available techniques: SHAP, Integrated Gradients, Attention Analysis")
    
    
 
    
    def visualize_attention_weights(self, attention_weights: np.ndarray, 
                                    save_path: Optional[str] = None) -> plt.Figure:

        modalities = ['EHR', 'Vitals', 'Imaging', 'Notes', 'Surgery']
        
        # Handle different shapes
        if attention_weights.ndim == 3:
            # (num_heads, 5, 5) -> average across heads
            avg_attention = attention_weights.mean(axis=0)
        elif attention_weights.ndim == 2:
            # (5, 5) -> use directly
            avg_attention = attention_weights
        elif attention_weights.ndim == 1:
            # (5,) -> create 2D visualization using outer product
            avg_attention = np.outer(attention_weights, attention_weights)
            avg_attention = avg_attention / avg_attention.sum()
        else:
            # Unexpected -> create identity-like matrix
            print(f"Warning: Unexpected attention shape {attention_weights.shape}")
            avg_attention = np.eye(5) * 0.2
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(avg_attention, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=modalities, yticklabels=modalities,
                   square=True, cbar_kws={'label': 'Attention Weight'}, ax=ax)
        
        ax.set_title('Cross-Modal Attention Patterns', fontsize=14, fontweight='bold')
        ax.set_xlabel('Key Modalities', fontsize=12)
        ax.set_ylabel('Query Modalities', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Attention visualization saved to: {save_path}")
        
        return fig
    
    
    def get_modality_importance(self, attention_weights: np.ndarray) -> Dict[str, float]:

        modalities = ['EHR', 'Vitals', 'Imaging', 'Notes', 'Surgery']
        
        # Handle different attention weight shapes
        if attention_weights.ndim == 3:
            # Shape: (num_heads, num_modalities, num_modalities)
            avg_attention = attention_weights.mean(axis=0)
        elif attention_weights.ndim == 2:
            # Shape: (num_modalities, num_modalities)
            avg_attention = attention_weights
        elif attention_weights.ndim == 1:
            # Shape: (num_modalities,) - already importance scores
            importance = attention_weights / attention_weights.sum()
            return {mod: float(imp) for mod, imp in zip(modalities, importance)}
        else:
            # Unexpected shape - use uniform distribution
            print(f"Warning: Unexpected attention shape {attention_weights.shape}, using uniform importance")
            importance = np.ones(len(modalities)) / len(modalities)
            return {mod: float(imp) for mod, imp in zip(modalities, importance)}
        
        # For 2D matrix: calculate importance as sum of incoming attention
        if avg_attention.shape == (5, 5):
            importance = avg_attention.sum(axis=0)
            importance = importance / importance.sum()  # Normalize
        else:
            # Fallback
            print(f"Warning: Unexpected 2D attention shape {avg_attention.shape}, using uniform importance")
            importance = np.ones(len(modalities)) / len(modalities)
        
        return {mod: float(imp) for mod, imp in zip(modalities, importance)}
    
    

    def integrated_gradients(self, batch: Dict, target_output: str = 'mortality',
                           num_steps: int = 50) -> Dict[str, np.ndarray]:

        
        # (needed for LSTM/RNN backward pass)
        original_mode = self.model.training
        self.model.train()
        
        # Create baseline (zeros)
        baseline = {k: torch.zeros_like(v) for k, v in batch.items()}
        
        # Store gradients for each modality
        attributions = {}
        
        for modality in ['ehr', 'timeseries', 'images', 'notes', 'surgery']:
            grads = []
            
            for step in range(num_steps + 1):
                alpha = step / num_steps
                
                # Interpolate between baseline and input
                interpolated_batch = {}
                for k, v in batch.items():
                    if k == modality:
                        interpolated_batch[k] = baseline[k] + alpha * (v - baseline[k])
                        interpolated_batch[k].requires_grad = True
                    else:
                        interpolated_batch[k] = v.clone()
                
                # Forward pass
                outputs = self.model(interpolated_batch)
                target_score = outputs[target_output].sum()
                
                # Backward pass
                if interpolated_batch[modality].grad is not None:
                    interpolated_batch[modality].grad.zero_()
                target_score.backward(retain_graph=False)
                
                # Store gradients
                grads.append(interpolated_batch[modality].grad.detach().cpu().numpy())
            
            # Compute attribution: (input - baseline) * average_gradients
            avg_grads = np.mean(grads, axis=0)
            delta = (batch[modality] - baseline[modality]).detach().cpu().numpy()
            attributions[modality] = delta * avg_grads
        
        # Restore original model mode
        self.model.train(original_mode)
        
        return attributions
    
    
    def summarize_attributions(self, attributions: Dict[str, np.ndarray]) -> Dict[str, float]:

        importance = {}
        for modality, attr in attributions.items():
            # Use L1 norm as importance measure
            importance[modality] = float(np.abs(attr).sum())
        
        # Normalize
        total = sum(importance.values())
        if total > 0:
            importance = {k: v/total for k, v in importance.items()}
        
        return importance
    
    

    
    def compute_shap_values(self, batch: Dict, background_batch: Dict,
                           target_output: str = 'mortality',
                           num_samples: int = 100) -> Dict[str, np.ndarray]:

        self.model.eval()
        
        with torch.no_grad():
            # Get prediction for original input
            base_output = self.model(batch)[target_output].cpu().numpy()
            
            # Get prediction for background
            bg_output = self.model(background_batch)[target_output].cpu().numpy()
        
        shap_values = {}
        
        for modality in ['ehr', 'timeseries', 'images', 'notes', 'surgery']:
            modality_shap = []
            
            for _ in range(num_samples):
                # Random mask
                mask = torch.rand_like(batch[modality]) > 0.5
                
                # Perturbed input: mix between input and background
                perturbed_batch = {}
                for k, v in batch.items():
                    if k == modality:
                        perturbed_batch[k] = torch.where(mask, v, background_batch[k])
                    else:
                        perturbed_batch[k] = v.clone()
                
                with torch.no_grad():
                    perturbed_output = self.model(perturbed_batch)[target_output].cpu().numpy()
                
                # Contribution = difference from background
                contribution = (perturbed_output - bg_output) * mask.cpu().numpy()
                modality_shap.append(contribution)
            
            # Average contributions
            shap_values[modality] = np.mean(modality_shap, axis=0)
        
        return shap_values
    
    

    
    def get_top_features(self, attributions: Dict[str, np.ndarray], 
                        top_k: int = 10) -> Dict[str, List[Tuple[str, float]]]:

        top_features = {}
        
        for modality, attr in attributions.items():
            # Flatten and get absolute values
            flat_attr = np.abs(attr).flatten()
            
            # Get feature names
            if modality == 'ehr':
                names = self.feature_names['ehr']
            elif modality == 'timeseries':
                # For time series, create names for each time step
                names = [f"{vital}_t{t}" for t in range(48) 
                        for vital in self.feature_names['vitals']]
            elif modality == 'images':
                names = self.feature_names['image']
            elif modality == 'notes':
                names = self.feature_names['notes']
            elif modality == 'surgery':
                names = self.feature_names['surgery']
            
            # Get top-k
            top_indices = np.argsort(flat_attr)[-top_k:][::-1]
            top_features[modality] = [(names[i], float(flat_attr[i])) 
                                     for i in top_indices if i < len(names)]
        
        return top_features
    
    

    
    def generate_counterfactuals(self, batch: Dict, target_output: str = 'mortality',
                                desired_outcome: float = 0.3, 
                                max_iterations: int = 100) -> Dict:

        
        original_mode = self.model.training
        self.model.train()
        
        # Clone batch and enable gradients
        counterfactual = {k: v.clone().detach().requires_grad_(True) 
                         for k, v in batch.items()}
        
        # Optimizer
        optimizer = torch.optim.Adam([counterfactual[k] for k in counterfactual.keys()], 
                                     lr=0.01)
        
        original_output = self.model(batch)[target_output].item()
        
        for iteration in range(max_iterations):
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(counterfactual)
            current_output = outputs[target_output]
            
            # Loss: distance to desired outcome + regularization (minimal change)
            outcome_loss = (current_output - desired_outcome) ** 2
            
            # L2 regularization to minimize changes
            change_loss = sum([(counterfactual[k] - batch[k]).pow(2).sum() 
                              for k in counterfactual.keys()])
            
            loss = outcome_loss + 0.1 * change_loss
            loss.backward()
            optimizer.step()
            
            # Check convergence
            if abs(current_output.item() - desired_outcome) < 0.01:
                break
        
        # Calculate changes
        changes = {}
        for k in counterfactual.keys():
            delta = (counterfactual[k] - batch[k]).detach().cpu().numpy()
            changes[k] = {
                'absolute_change': delta,
                'relative_change': float(np.abs(delta).sum())
            }
        
        final_output = self.model(counterfactual)[target_output].item()
        
        # Restore original model mode
        self.model.train(original_mode)
        
        return {
            'original_risk': original_output,
            'counterfactual_risk': final_output,
            'desired_risk': desired_outcome,
            'changes_needed': changes,
            'achieved': abs(final_output - desired_outcome) < 0.05
        }
    
    

    
    def generate_clinical_report(self, patient_data: Dict, prediction_results: Dict,
                                 attention_weights: np.ndarray,
                                 include_counterfactual: bool = True) -> str:

        report = []
        report.append("=" * 80)
        report.append("CLINICAL DECISION SUPPORT REPORT - WITH EXPLANATIONS")
        report.append("=" * 80)
        
        # Risk Assessment
        report.append("\n📊 RISK ASSESSMENT:")
        report.append("-" * 80)
        for task, score in prediction_results['risk_scores'].items():
            level = prediction_results['risk_levels'][task]
            emoji = "🔴" if level == "High" else "🟡" if level == "Medium" else "🟢"
            report.append(f"  {emoji} {task.replace('_', ' ').title():20s}: {score:.1%} ({level} Risk)")
        
        # Recommended Action
        report.append("\n💡 RECOMMENDED ACTION:")
        report.append("-" * 80)
        report.append(f"  → {prediction_results['recommended_action']}")
        report.append(f"  Confidence: {prediction_results['action_confidence']:.3f}")
        
        # Modality Importance
        report.append("\n🔍 MODALITY IMPORTANCE (Based on Attention):")
        report.append("-" * 80)
        modality_importance = self.get_modality_importance(attention_weights)
        sorted_modalities = sorted(modality_importance.items(), 
                                  key=lambda x: x[1], reverse=True)
        for modality, importance in sorted_modalities:
            bar = "█" * int(importance * 50)
            report.append(f"  {modality:15s}: {bar} {importance:.1%}")
        
        # Integrated Gradients Analysis
        report.append("\n📈 FEATURE ATTRIBUTION ANALYSIS:")
        report.append("-" * 80)
        
        # Compute attributions for mortality (highest risk typically)
        highest_risk = max(prediction_results['risk_scores'].items(), 
                          key=lambda x: x[1])
        target = highest_risk[0]
        
        report.append(f"  Analyzing: {target.replace('_', ' ').title()}")
        
        attributions = self.integrated_gradients(patient_data, target_output=target)
        attr_importance = self.summarize_attributions(attributions)
        
        report.append("\n  Modality Contributions:")
        for modality, importance in sorted(attr_importance.items(), 
                                          key=lambda x: x[1], reverse=True):
            report.append(f"    • {modality:15s}: {importance:.1%}")
        
        # Top Features
        top_features = self.get_top_features(attributions, top_k=5)
        report.append("\n  Top Contributing Features per Modality:")
        for modality, features in top_features.items():
            if features:
                report.append(f"\n    {modality.upper()}:")
                for feat_name, importance in features[:3]:  # Show top 3
                    report.append(f"      • {feat_name}: {importance:.4f}")
        
        # Counterfactual Analysis (if high risk)
        if include_counterfactual and highest_risk[1] > 0.5:
            report.append("\n🎯 COUNTERFACTUAL ANALYSIS:")
            report.append("-" * 80)
            report.append(f"  What would reduce {target.replace('_', ' ')} risk to 30%?")
            
            cf_result = self.generate_counterfactuals(patient_data, 
                                                     target_output=target,
                                                     desired_outcome=0.3)
            
            report.append(f"\n  Original Risk: {cf_result['original_risk']:.1%}")
            report.append(f"  Target Risk: {cf_result['desired_risk']:.1%}")
            report.append(f"  Achievable: {'Yes ✓' if cf_result['achieved'] else 'No ✗'}")
            
            if cf_result['achieved']:
                report.append("\n  Required Changes (by modality):")
                sorted_changes = sorted(cf_result['changes_needed'].items(),
                                      key=lambda x: x[1]['relative_change'],
                                      reverse=True)
                for modality, change_info in sorted_changes[:3]:
                    report.append(f"    • {modality}: {change_info['relative_change']:.2f} units")
        
        # Q-Values for Actions
        report.append("\n📊 ACTION Q-VALUES:")
        report.append("-" * 80)
        for action, q_val in prediction_results['q_values'].items():
            marker = "★" if action == prediction_results['recommended_action'] else " "
            report.append(f"  {marker} {action:25s}: {q_val:.4f}")
        
        report.append("\n" + "=" * 80)
        report.append("INTERPRETATION GUIDE:")
        report.append("-" * 80)
        report.append("• Modality Importance: Shows which data sources were most influential")
        report.append("• Feature Attribution: Identifies specific features driving the prediction")
        report.append("• Counterfactual: Suggests interventions to improve outcomes")
        report.append("• Q-Values: Expected value of each clinical action")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    

    def create_explanation_dashboard(self, patient_data: Dict, 
                                    prediction_results: Dict,
                                    attention_weights: np.ndarray,
                                    save_path: Optional[str] = None) -> plt.Figure:

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Risk Scores
        ax1 = fig.add_subplot(gs[0, :2])
        risks = list(prediction_results['risk_scores'].values())
        risk_names = [k.replace('_', ' ').title() 
                     for k in prediction_results['risk_scores'].keys()]
        colors = ['red' if r > 0.7 else 'orange' if r > 0.3 else 'green' 
                 for r in risks]
        ax1.barh(risk_names, risks, color=colors, alpha=0.7)
        ax1.set_xlabel('Risk Score', fontweight='bold')
        ax1.set_title('Risk Assessment', fontweight='bold', fontsize=14)
        ax1.set_xlim(0, 1)
        for i, (name, risk) in enumerate(zip(risk_names, risks)):
            ax1.text(risk + 0.02, i, f'{risk:.1%}', va='center')
        
        # 2. Modality Importance
        ax2 = fig.add_subplot(gs[0, 2])
        modality_imp = self.get_modality_importance(attention_weights)
        ax2.pie(modality_imp.values(), labels=modality_imp.keys(), 
               autopct='%1.1f%%', startangle=90)
        ax2.set_title('Modality Importance', fontweight='bold', fontsize=12)
        
        # 3. Attention Heatmap
        ax3 = fig.add_subplot(gs[1, :])
        modalities = ['EHR', 'Vitals', 'Imaging', 'Notes', 'Surgery']
        
        # Handle different attention shapes
        if attention_weights.ndim == 3:
            avg_attention = attention_weights.mean(axis=0)
        elif attention_weights.ndim == 2:
            avg_attention = attention_weights
        elif attention_weights.ndim == 1:
            # Create 2D matrix from 1D importance scores
            avg_attention = np.outer(attention_weights, attention_weights)
            avg_attention = avg_attention / avg_attention.sum()
        else:
            avg_attention = np.eye(5) * 0.2
        
        im = ax3.imshow(avg_attention, cmap='YlOrRd', aspect='auto')
        ax3.set_xticks(range(len(modalities)))
        ax3.set_yticks(range(len(modalities)))
        ax3.set_xticklabels(modalities)
        ax3.set_yticklabels(modalities)
        ax3.set_title('Cross-Modal Attention Patterns', fontweight='bold', fontsize=14)
        plt.colorbar(im, ax=ax3, label='Attention Weight')
        
        # Add values to cells
        for i in range(len(modalities)):
            for j in range(len(modalities)):
                ax3.text(j, i, f'{avg_attention[i, j]:.2f}',
                        ha='center', va='center', color='black', fontsize=9)
        
        # 4. Feature Attribution
        ax4 = fig.add_subplot(gs[2, :])
        target = max(prediction_results['risk_scores'].items(), key=lambda x: x[1])[0]
        attributions = self.integrated_gradients(patient_data, target_output=target)
        attr_importance = self.summarize_attributions(attributions)
        
        modalities_list = list(attr_importance.keys())
        importances = list(attr_importance.values())
        ax4.bar(modalities_list, importances, color='steelblue', alpha=0.7)
        ax4.set_ylabel('Attribution Score', fontweight='bold')
        ax4.set_title(f'Feature Attribution - {target.replace("_", " ").title()}', 
                     fontweight='bold', fontsize=14)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Clinical Decision Support - Explainability Dashboard', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  ✓ Dashboard saved to: {save_path}")
        
        return fig
    
    

    def assess_prediction_confidence(self, batch: Dict, 
                                    num_mc_samples: int = 30) -> Dict[str, Dict]:

        self.model.train()  # Enable dropout
        
        predictions = {'mortality': [], 'icu': [], 'complications': []}
        
        with torch.no_grad():
            for _ in range(num_mc_samples):
                outputs = self.model(batch)
                predictions['mortality'].append(outputs['mortality'].cpu().numpy())
                predictions['icu'].append(outputs['icu'].cpu().numpy())
                predictions['complications'].append(outputs['complications'].cpu().numpy())
        
        self.model.eval()  # Disable dropout
        
        # Calculate statistics
        confidence_stats = {}
        for task in predictions.keys():
            preds = np.array(predictions[task])
            confidence_stats[task] = {
                'mean': float(preds.mean()),
                'std': float(preds.std()),
                'ci_lower': float(np.percentile(preds, 2.5)),
                'ci_upper': float(np.percentile(preds, 97.5)),
                'uncertainty': float(preds.std())
            }
        
        return confidence_stats



def print_explanation_summary(explainer: SurgicalXAIExplainer,
                             patient_data: Dict,
                             prediction_results: Dict,
                             attention_weights: np.ndarray):
    """
    Print a concise explanation summary.
    """
    print("\n" + "="*80)
    print("EXPLAINABILITY SUMMARY")
    print("="*80)
    
    # Modality importance
    modality_imp = explainer.get_modality_importance(attention_weights)
    print("\n🔍 Most Important Data Sources:")
    for i, (mod, imp) in enumerate(sorted(modality_imp.items(), 
                                         key=lambda x: x[1], reverse=True), 1):
        print(f"  {i}. {mod}: {imp:.1%}")
    
    # Confidence assessment
    print("\n📊 Prediction Confidence:")
    confidence = explainer.assess_prediction_confidence(patient_data, num_mc_samples=20)
    for task, stats in confidence.items():
        print(f"  {task.title()}: {stats['mean']:.1%} ± {stats['std']:.1%}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    print("XAI Explainer Module loaded successfully!")
    print("\nAvailable XAI techniques:")
    print("  1. Attention Visualization")
    print("  2. Integrated Gradients")
    print("  3. SHAP-style Explanations")
    print("  4. Feature Importance Analysis")
    print("  5. Counterfactual Analysis")
    print("  6. Clinical Explanation Reports")
    print("  7. Visualization Dashboards")
    print("  8. Confidence Calibration")