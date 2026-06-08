"""
@jan,2026
@manjara hasin - UPDATED for HybridPatientData
=================================================================================
Two-Stage Architecture for Surgical Risk Prediction and Action Recommendation
UPDATED: Works with hybrid MIMIC-IV + Synthetic data
=================================================================================

Stage-1: Enhanced Transformer-Based Risk Prediction (256-512 dims)
Stage-2: Conservative Q-Learning for Action Recommendation
=================================================================================
"""

import os
import numpy as np
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import GradientBoostingRegressor

import warnings
warnings.filterwarnings('ignore')

# Set seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# HYBRID DATA STRUCTURE (from your new generator)
@dataclass
class HybridPatientData:
    """Container for hybrid patient data (real + synthetic)"""
    patient_id: int
    
    # Real data components
    real_cxr_path: Optional[str]
    real_cxr_features: np.ndarray
    real_waveform_path: Optional[str]
    real_waveform_data: np.ndarray
    real_clinical_text: str
    
    # Synthetic/derived components
    ehr_data: np.ndarray
    time_series: np.ndarray
    clinical_notes_embedding: np.ndarray
    surgery_info: np.ndarray
    
    # Outcomes and metadata
    outcomes: Dict[str, int]
    action_taken: int
    reward: float
    metadata: Dict = None


# DATA PREPROCESSING (UPDATED for Hybrid Data)
def preprocess_data(train_patients, val_patients, test_patients):
    """Preprocessing for hybrid data structure"""
    print("\n" + "="*80)
    print("DATA PREPROCESSING (HYBRID)")
    print("="*80)
    
    def extract_all_data(patients):
        """Extract data from HybridPatientData objects"""
        return (
            np.array([p.ehr_data for p in patients]),
            np.array([p.time_series for p in patients]),
            np.array([p.real_cxr_features for p in patients]),  # Using real CXR features
            np.array([p.clinical_notes_embedding for p in patients]),  # Using embeddings
            np.array([p.surgery_info for p in patients]),
            np.array([p.outcomes['mortality'] for p in patients]),
            np.array([p.outcomes['icu_admission'] for p in patients]),
            np.array([p.outcomes['complications'] for p in patients]),
            np.array([p.action_taken for p in patients]),
            np.array([p.reward for p in patients])
        )
    
    train_data = extract_all_data(train_patients)
    val_data = extract_all_data(val_patients)
    test_data = extract_all_data(test_patients)
    
    # Initialize scalers
    scalers = {
        'ehr': StandardScaler(),
        'timeseries': StandardScaler(),
        'images': StandardScaler(),
        'notes': StandardScaler(),
        'surgery': StandardScaler()
    }
    
    # Fit on train data
    print("Fitting scalers on training data...")
    scalers['ehr'].fit(train_data[0])
    scalers['images'].fit(train_data[2])  # real_cxr_features
    scalers['notes'].fit(train_data[3])    # clinical_notes_embedding
    scalers['surgery'].fit(train_data[4])
    
    train_ts_flat = train_data[1].reshape(-1, 6)
    scalers['timeseries'].fit(train_ts_flat)
    print("✅ All scalers fitted")
    
    # Transform function
    def transform_all_data(data, scalers):
        ehr, ts, img, notes, surg, mort, icu, comp, actions, rewards = data
        
        ehr_scaled = scalers['ehr'].transform(ehr)
        img_scaled = scalers['images'].transform(img)
        notes_scaled = scalers['notes'].transform(notes)
        surg_scaled = scalers['surgery'].transform(surg)
        
        ts_flat = ts.reshape(-1, 6)
        ts_scaled = scalers['timeseries'].transform(ts_flat).reshape(-1, 48, 6)
        
        return ehr_scaled, ts_scaled, img_scaled, notes_scaled, surg_scaled, mort, icu, comp, actions, rewards
    
    # Transform all datasets
    train_transformed = transform_all_data(train_data, scalers)
    val_transformed = transform_all_data(val_data, scalers)
    test_transformed = transform_all_data(test_data, scalers)
    
    print(f"\nClass Distribution (Training):")
    print(f"  Mortality: {train_transformed[5].mean():.1%}")
    print(f"  ICU: {train_transformed[6].mean():.1%}")
    print(f"  Complications: {train_transformed[7].mean():.1%}")
    
    # Count real data usage
    real_cxr_count = sum([1 for p in train_patients if p.real_cxr_path is not None])
    real_waveform_count = sum([1 for p in train_patients if p.real_waveform_path is not None])
    
    print(f"\nReal Data Usage (Training):")
    print(f"  Real CXR Images: {real_cxr_count}/{len(train_patients)} ({real_cxr_count/len(train_patients)*100:.1f}%)")
    print(f"  Real Waveforms: {real_waveform_count}/{len(train_patients)} ({real_waveform_count/len(train_patients)*100:.1f}%)")
    print(f"  Real Clinical Notes: {len(train_patients)}/{len(train_patients)} (100.0%)")
    
    print(f"\nData Shapes:")
    print(f"  EHR: {train_transformed[0].shape}")
    print(f"  Time-series: {train_transformed[1].shape}")
    print(f"  Images (Real CXR Features): {train_transformed[2].shape}")
    print(f"  Clinical Notes (Embeddings): {train_transformed[3].shape}")
    print(f"  Surgery Info: {train_transformed[4].shape}")
    
    return {
        'train': train_transformed,
        'val': val_transformed,
        'test': test_transformed,
        'scalers': scalers
    }


# PyTorch Dataset
class MultimodalDataset(Dataset):
    """PyTorch Dataset for pre-scaled data"""
    def __init__(self, ehr, ts, img, notes, surg, mort, icu, comp, actions, rewards):
        self.ehr = torch.FloatTensor(ehr)
        self.timeseries = torch.FloatTensor(ts)
        self.images = torch.FloatTensor(img)
        self.notes = torch.FloatTensor(notes)
        self.surgery = torch.FloatTensor(surg)
        self.mortality = torch.FloatTensor(mort)
        self.icu = torch.FloatTensor(icu)
        self.complications = torch.FloatTensor(comp)
        self.actions = torch.LongTensor(actions)
        self.rewards = torch.FloatTensor(rewards)
    
    def __len__(self):
        return len(self.ehr)
    
    def __getitem__(self, idx):
        return {
            'ehr': self.ehr[idx],
            'timeseries': self.timeseries[idx],
            'images': self.images[idx],
            'notes': self.notes[idx],
            'surgery': self.surgery[idx],
            'mortality': self.mortality[idx].unsqueeze(0),
            'icu': self.icu[idx].unsqueeze(0),
            'complications': self.complications[idx].unsqueeze(0),
            'action': self.actions[idx],
            'reward': self.rewards[idx]
        }


# Modality Encoders
class EHREncoder(nn.Module):
    def __init__(self, input_dim=30, d_model=512, nhead=16, num_layers=4, dropout=0.1):
        super().__init__()
        self.feature_embedding = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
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
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        
        self.attention_heads = 8
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=self.attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim)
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
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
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
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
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
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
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


# Fusion
class CrossModalAttentionFusion(nn.Module):
    def __init__(self, d_model=512, num_modalities=5, num_fusion_layers=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_modalities = num_modalities
        
        self.fusion_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=16,
                dropout=dropout,
                batch_first=True
            ) for _ in range(num_fusion_layers)
        ])
        
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_fusion_layers)
        ])
        
        self.output_proj = nn.Sequential(
            nn.Linear(d_model * num_modalities, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
    
    def forward(self, modality_embeddings):
        x = torch.stack(modality_embeddings, dim=1)
        
        for fusion_layer, layer_norm in zip(self.fusion_layers, self.layer_norms):
            attn_out, attention_weights = fusion_layer(x, x, x)
            x = layer_norm(x + attn_out)
        
        x = x.view(x.size(0), -1)
        unified_state = self.output_proj(x)
        
        return unified_state, attention_weights


# STAGE-1: Risk Prediction
class Stage1_RiskPrediction(nn.Module):
    def __init__(self, state_dim=512, hidden_dim=256, dropout=0.3):
        super().__init__()
        
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim)
        )
        
        self.mortality_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.icu_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.complications_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, unified_state):
        shared_features = self.shared(unified_state)
        
        return {
            'mortality': self.mortality_head(shared_features),
            'icu': self.icu_head(shared_features),
            'complications': self.complications_head(shared_features)
        }


# STAGE-2: Conservative Q-Learning
class Stage2_ConservativeQLearning:
    def __init__(self, state_dim=512, num_actions=3, gamma=0.99, alpha=1.0):
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.gamma = gamma
        self.alpha = alpha
        
        print(f"\n  Initializing Stage-2: Conservative Q-Learning")
        print(f"    State dim: {state_dim}")
        print(f"    Actions: {num_actions}")
        
        self.q_networks = [
            GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=5,
                min_samples_split=20, subsample=0.8, random_state=42 + i
            )
            for i in range(3)
        ]
        
        self.target_networks = None
        self.scaler = StandardScaler()
        self.fitted = False
        self.action_names = ['Standard Care', 'Increased Monitoring', 'ICU Admission']
    
    def prepare_state_action(self, states, actions):
        batch_size = len(states)
        action_onehot = np.zeros((batch_size, self.num_actions))
        action_onehot[np.arange(batch_size), actions] = 1
        return np.concatenate([states, action_onehot], axis=1)
    
    def get_q_values(self, states, use_target=False):
        if states.ndim == 1:
            states = states.reshape(1, -1)
        
        batch_size = len(states)
        all_q_values = np.zeros((batch_size, self.num_actions))
        
        if not self.fitted:
            return all_q_values
        
        networks = self.target_networks if (use_target and self.target_networks is not None) else self.q_networks
        
        for action in range(self.num_actions):
            actions_batch = np.full(batch_size, action)
            state_action = self.prepare_state_action(states, actions_batch)
            state_action = self.scaler.transform(state_action)
            
            q_pred = np.mean([net.predict(state_action) for net in networks], axis=0)
            all_q_values[:, action] = q_pred
        
        return all_q_values
    
    def compute_bellman_targets(self, states, actions, rewards, next_states, dones):
        if not self.fitted:
            return rewards
        
        next_q_values = self.get_q_values(next_states, use_target=True)
        max_next_q = np.max(next_q_values, axis=1)
        targets = rewards + self.gamma * max_next_q * (1 - dones)
        return targets
    
    def fit(self, replay_buffer, num_iterations=10, batch_size=256, verbose=True):
        if verbose:
            print("\n  Training Stage-2...")
        
        states = replay_buffer['states']
        actions = replay_buffer['actions']
        rewards = replay_buffer['rewards']
        next_states = replay_buffer['next_states']
        dones = replay_buffer['dones']
        
        N = len(states)
        
        sample_states = states[:min(1000, N)]
        sample_actions = np.random.choice(self.num_actions, size=len(sample_states))
        sample_sa = self.prepare_state_action(sample_states, sample_actions)
        self.scaler.fit(sample_sa)
        
        for iteration in range(num_iterations):
            indices = np.random.permutation(N)
            
            for start_idx in range(0, N, batch_size):
                end_idx = min(start_idx + batch_size, N)
                batch_indices = indices[start_idx:end_idx]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_rewards = rewards[batch_indices]
                batch_next_states = next_states[batch_indices]
                batch_dones = dones[batch_indices]
                
                targets = self.compute_bellman_targets(
                    batch_states, batch_actions, batch_rewards,
                    batch_next_states, batch_dones
                )
                
                state_action = self.prepare_state_action(batch_states, batch_actions)
                state_action_scaled = self.scaler.transform(state_action)
                
                for net in self.q_networks:
                    net.fit(state_action_scaled, targets)
            
            if iteration == 0:
                self.fitted = True
                if self.target_networks is None:
                    self.target_networks = deepcopy(self.q_networks)
            
            if (iteration + 1) % 3 == 0:
                self.target_networks = deepcopy(self.q_networks)
            
            if verbose and (iteration + 1) % 2 == 0:
                sample_idx = np.random.choice(N, size=min(500, N), replace=False)
                sample_targets = self.compute_bellman_targets(
                    states[sample_idx], actions[sample_idx], rewards[sample_idx],
                    next_states[sample_idx], dones[sample_idx]
                )
                
                sample_sa = self.scaler.transform(
                    self.prepare_state_action(states[sample_idx], actions[sample_idx])
                )
                current_q = np.mean([net.predict(sample_sa) for net in self.q_networks], axis=0)
                td_error = np.mean((current_q - sample_targets) ** 2)
                
                print(f"    Iteration {iteration+1}/{num_iterations} | TD Error: {td_error:.4f}")
        
        if verbose:
            print("    ✓ Stage-2 training complete")
    
    def recommend_action(self, state):
        if not self.fitted:
            raise ValueError("Q-networks not fitted yet. Call fit() first.")
        q_values = self.get_q_values(state.reshape(1, -1))[0]
        return np.argmax(q_values)
    
    def get_action_values(self, state):
        if not self.fitted:
            raise ValueError("Q-networks not fitted yet. Call fit() first.")
        return self.get_q_values(state.reshape(1, -1))[0]
    
    def explain_recommendation(self, state):
        q_values = self.get_action_values(state)
        best_action = np.argmax(q_values)
        
        return {
            'recommended_action': self.action_names[best_action],
            'action_index': best_action,
            'q_values': {self.action_names[i]: float(q_values[i]) for i in range(self.num_actions)},
            'confidence': float(q_values[best_action] - q_values.mean())
        }


# Complete Architecture
class TwoStageArchitecture(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.ehr_encoder = EHREncoder(30, 512, 16, 4)
        self.timeseries_encoder = BiLSTMTimeSeriesEncoder(6, 256, 512, 3)
        self.image_encoder = VisionTransformerEncoder(128, 16, 512, 16, 6)
        self.text_encoder = BERTStyleTextEncoder(256, 16, 512, 16, 6)
        self.surgery_encoder = TransformerSurgeryEncoder(15, 512, 8, 3)
        
        self.fusion = CrossModalAttentionFusion(512, 5, 3)
        
        print("\nStage-1: Risk Prediction (512 → 256 → heads)")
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
        
        return {
            'unified_state': unified_state,
            'attention_weights': attention_weights,
            **risk_predictions
        }
    
    def get_unified_state(self, batch):
        with torch.no_grad():
            outputs = self.forward(batch)
        return outputs['unified_state'].cpu().numpy()


# TRAINING UTILITIES
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce)
        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()


def get_lr_scheduler_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_stage1_epoch(model, loader, optimizer, criterion, device, accum_steps=4, scheduler=None):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for i, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        outputs = model(batch)
        
        loss = (criterion(outputs['mortality'], batch['mortality']) +
                criterion(outputs['icu'], batch['icu']) +
                criterion(outputs['complications'], batch['complications'])) / 3.0
        
        loss = loss / accum_steps
        loss.backward()
        
        if (i + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            if scheduler:
                scheduler.step()
        
        total_loss += loss.item() * accum_steps
    
    return total_loss / len(loader)


def evaluate_stage1(model, loader, device):
    model.eval()
    preds = {'mortality': [], 'icu': [], 'complications': []}
    labels = {'mortality': [], 'icu': [], 'complications': []}
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(batch)
            
            for task in ['mortality', 'icu', 'complications']:
                preds[task].extend(outputs[task].cpu().numpy().flatten())
                labels[task].extend(batch[task].cpu().numpy().flatten())
    
    aucs = {f'{task}_auc': roc_auc_score(labels[task], preds[task]) 
            for task in ['mortality', 'icu', 'complications']}
    aucs['mean_auc'] = sum(aucs.values()) / 3
    
    return aucs, preds, labels


def prepare_rl_replay_buffer(model, loader, device):
    model.eval()
    
    states = []
    actions = []
    rewards = []
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(batch)
            
            unified_states = outputs['unified_state'].cpu().numpy()
            batch_actions = batch['action'].cpu().numpy()
            batch_rewards = batch['reward'].cpu().numpy()
            
            states.append(unified_states)
            actions.append(batch_actions)
            rewards.append(batch_rewards)
    
    states = np.concatenate(states, axis=0)
    actions = np.concatenate(actions, axis=0)
    rewards = np.concatenate(rewards, axis=0)
    
    replay_buffer = {
        'states': states,
        'actions': actions,
        'rewards': rewards,
        'next_states': states,
        'dones': np.ones(len(states))
    }
    
    return replay_buffer


# MAIN TRAINING FUNCTION
def train_improved_architecture(dataset_path='hybrid_mimic_synthetic_dataset.pkl'):
    """
    Main training function - UPDATED for HybridPatientData
    """
    
    # Load data
    print("\n" + "="*80)
    print("LOADING HYBRID MIMIC-IV DATASET")
    print("="*80)
    print(f"\nLoading from: {dataset_path}")
    
    with open(dataset_path, 'rb') as f:
        patients = pickle.load(f)
    
    print(f"✓ Loaded {len(patients)} patients")
    
    # Verify data type
    if patients and hasattr(patients[0], 'real_cxr_path'):
        print("✓ Confirmed: HybridPatientData format")
        real_data_count = sum([1 for p in patients if p.real_cxr_path is not None])
        print(f"  Patients with real CXR: {real_data_count}/{len(patients)}")
    else:
        print("⚠ Warning: Data may not be in HybridPatientData format")
    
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
    
    # STAGE-1 TRAINING
    print("\n" + "="*80)
    print("STAGE-1 TRAINING: RISK PREDICTION")
    print("="*80)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    
    num_epochs = 60
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = len(train_loader) * 5
    scheduler = get_lr_scheduler_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    
    best_val_auc = 0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        train_loss = train_stage1_epoch(model, train_loader, optimizer, criterion, device, 4, scheduler)
        val_metrics, _, _ = evaluate_stage1(model, val_loader, device)
        
        print(f"\nEpoch {epoch+1}/{num_epochs} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val AUCs: Mort={val_metrics['mortality_auc']:.4f}, "
              f"ICU={val_metrics['icu_auc']:.4f}, Comp={val_metrics['complications_auc']:.4f}")
        print(f"  Mean AUC: {val_metrics['mean_auc']:.4f}")
        
        if val_metrics['mean_auc'] > best_val_auc + 0.0001:
            best_val_auc = val_metrics['mean_auc']
            patience_counter = 0
            torch.save(model.state_dict(), 'hybrid_stage1_best_model.pth')
            print("  ✓ Best model saved!")
        else:
            patience_counter += 1
            if patience_counter >= 25:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Load best Stage-1 model
    model.load_state_dict(torch.load('hybrid_stage1_best_model.pth'))
    test_metrics_s1, test_preds, test_labels = evaluate_stage1(model, test_loader, device)
    
    print("\n" + "="*80)
    print("STAGE-1 TEST RESULTS")
    print("="*80)
    print(f"  Mortality AUC:      {test_metrics_s1['mortality_auc']:.4f}")
    print(f"  ICU Admission AUC:  {test_metrics_s1['icu_auc']:.4f}")
    print(f"  Complications AUC:  {test_metrics_s1['complications_auc']:.4f}")
    print(f"  Mean AUC:           {test_metrics_s1['mean_auc']:.4f}")
    
    # STAGE-2 TRAINING
    print("\n" + "="*80)
    print("STAGE-2 TRAINING: OFFLINE RL")
    print("="*80)
    
    print("\nExtracting unified patient states...")
    train_replay_buffer = prepare_rl_replay_buffer(model, train_loader, device)
    print(f"  ✓ Train replay buffer: {len(train_replay_buffer['states'])} samples")
    
    model.stage2 = Stage2_ConservativeQLearning(state_dim=512, num_actions=3, gamma=0.99, alpha=1.0)
    model.stage2.fit(train_replay_buffer, num_iterations=10, batch_size=256)
    
    # FINAL EVALUATION
    print("\n" + "="*80)
    print("FINAL EVALUATION")
    print("="*80)
    
    test_replay_buffer = prepare_rl_replay_buffer(model, test_loader, device)
    test_states = test_replay_buffer['states']
    test_actions = test_replay_buffer['actions']
    test_rewards = test_replay_buffer['rewards']
    
    recommended_actions = np.array([model.stage2.recommend_action(s) for s in test_states])
    action_accuracy = np.mean(recommended_actions == test_actions)
    
    high_reward_mask = test_rewards > np.median(test_rewards)
    high_reward_accuracy = np.mean(recommended_actions[high_reward_mask] == test_actions[high_reward_mask])
    
    print(f"\nStage-1 (Risk Prediction):")
    print(f"  Mean AUC: {test_metrics_s1['mean_auc']:.4f}")
    
    print(f"\nStage-2 (Action Recommendation):")
    print(f"  Action agreement: {action_accuracy:.1%}")
    print(f"  High-reward action agreement: {high_reward_accuracy:.1%}")
    
    print("\n" + "="*80)
    if test_metrics_s1['mean_auc'] >= 0.95:
        print("🎯 TARGET ACHIEVED! 95%+ AUC ✅")
    else:
        print(f"AUC: {test_metrics_s1['mean_auc']*100:.1f}% (Target: 95%+)")
    print("="*80)
    
    # Save
    torch.save({
        'stage1_state_dict': model.state_dict(),
        'stage2_policy': model.stage2,
        'scalers': data['scalers']
    }, 'hybrid_two_stage_complete_model.pth')
    print("\n✓ Model saved to: hybrid_two_stage_complete_model.pth")
    
    return model, {'stage1': test_metrics_s1, 'stage2': {'action_accuracy': action_accuracy}}


if __name__ == "__main__":
    model, results = train_improved_architecture('hybrid_mimic_synthetic_dataset.pkl')
    print("\n✓ Training complete!")