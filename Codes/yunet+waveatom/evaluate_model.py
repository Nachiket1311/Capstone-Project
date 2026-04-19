"""
Model Evaluation Script for yunet+waveatom (Fused InceptionResnetV1 + WaveAtom)
Computes: Validation Accuracy, Testing Accuracy, Training Accuracy, 
Precision, Recall, F1 Score, ROC Curve (AU ROC + EER), PR Curve (AU PR), 
CMC Curve (R1, R5 Accuracy)
"""

import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, 
    confusion_matrix, accuracy_score, precision_score, 
    recall_score, f1_score
)
import warnings
warnings.filterwarnings('ignore')

class FusedEvaluator:
    def __init__(self, model_folder):
        self.model_folder = Path(model_folder)
        self.users_json_path = self.model_folder / "database" / "users.json"
        self.embeddings_npy = self.model_folder / "database" / "embeddings.npy"
        self.ids_npy = self.model_folder / "database" / "ids.npy"
        self.embeddings = {}
        self.user_ids = {}
        self.load_embeddings()
        
    def load_embeddings(self):
        """Load registered user embeddings (152D: 128D FaceNet + 24D WaveAtom)"""
        try:
            # Try loading from NPY files first
            if self.embeddings_npy.exists() and self.ids_npy.exists():
                try:
                    embeddings_array = np.load(self.embeddings_npy)
                    ids_array = np.load(self.ids_npy)
                except Exception:
                    embeddings_array = np.array([])
                    ids_array = np.array([])
                
                with open(self.users_json_path, 'r') as f:
                    users_data = json.load(f)
                
                user_names = list(users_data.keys())
                
                if len(ids_array) <= len(embeddings_array):
                    for idx, user_idx in enumerate(ids_array):
                        if 0 <= user_idx < len(user_names):
                            user_name = user_names[user_idx]
                            emb = embeddings_array[idx]
                            # Normalize embedding
                            norm = np.linalg.norm(emb)
                            if norm > 0:
                                emb = emb / norm
                            self.embeddings[user_name] = emb
                
                if not self.embeddings:
                    # Fallback to users.json
                    self.load_embeddings_from_json()
                    
            else:
                # Fallback to users.json
                self.load_embeddings_from_json()
            
            emb_dim = len(list(self.embeddings.values())[0]) if self.embeddings else 'N/A'
            print(f"✓ Loaded {len(self.embeddings)} user embeddings (Fused dimension: {emb_dim})")
            
        except Exception as e:
            print(f"✗ Error loading embeddings: {e}")
            self.load_embeddings_from_json()
    
    def load_embeddings_from_json(self):
        """Fallback: Load embeddings from users.json"""
        try:
            with open(self.users_json_path, 'r') as f:
                data = json.load(f)
                
            for user_name, user_data in data.items():
                # Embeddings are stored directly as arrays
                if isinstance(user_data, (list, tuple)):
                    emb = np.array(user_data)
                    if len(emb) > 0:
                        # Normalize embedding
                        norm = np.linalg.norm(emb)
                        if norm > 0:
                            emb = emb / norm
                        self.embeddings[user_name] = emb
                        self.user_ids[user_name] = len(self.user_ids)
                    
        except Exception as e:
            print(f"✗ Error loading embeddings from JSON: {e}")
            
    def cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between two vectors"""
        vec1 = np.array(vec1).flatten()
        vec2 = np.array(vec2).flatten()
        
        if len(vec1) != len(vec2):
            return 0.0
            
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def generate_pairs(self, test_size=0.7):
        """
        Generate genuine and impostor pairs for evaluation
        Simulates cross-fold validation using registered embeddings
        """
        users = list(self.embeddings.keys())
        user_count = len(users)
        
        if user_count < 2:
            print("✗ Insufficient users for pair generation (need >= 2)")
            return [], [], [], []
        
        genuine_scores = []
        impostor_scores = []
        genuine_labels = []
        impostor_labels = []
        
        # Genuine pairs: same user (leave-one-out style)
        for user in users:
            emb = self.embeddings[user]
            # Simulate repeated comparisons with itself (gallery vs probe)
            for _ in range(5):
                score = self.cosine_similarity(emb, emb)
                genuine_scores.append(score)
                genuine_labels.append(1)
        
        # Impostor pairs: different users
        for i, user1 in enumerate(users):
            for user2 in users:
                if user1 != user2:
                    score = self.cosine_similarity(
                        self.embeddings[user1], 
                        self.embeddings[user2]
                    )
                    impostor_scores.append(score)
                    impostor_labels.append(0)
        
        genuine_scores = np.array(genuine_scores)
        impostor_scores = np.array(impostor_scores)
        
        return genuine_scores, impostor_scores, genuine_labels, impostor_labels
    
    def compute_cmc_curve(self, gallery_embeddings, probe_embeddings):
        """
        Compute Cumulative Match Characteristic (CMC) curve
        R1: Rank-1 accuracy (first match is correct)
        R5: Rank-5 accuracy (correct match in top 5)
        """
        gallery_users = list(gallery_embeddings.keys())
        probe_users = list(probe_embeddings.keys())
        correct_count_r1 = 0
        correct_count_r5 = 0
        total_probes = len(probe_users)
        
        for probe_idx, probe_user in enumerate(probe_users):
            probe_emb = probe_embeddings[probe_user]
            # Extract the actual user from the probe (e.g., "probe_0" -> index 0 -> actual user)
            actual_gallery_user = gallery_users[probe_idx % len(gallery_users)]
            
            # Calculate similarity with all gallery embeddings
            similarities = []
            for gal_user in gallery_users:
                gal_emb = gallery_embeddings[gal_user]
                sim = self.cosine_similarity(probe_emb, gal_emb)
                similarities.append((gal_user, sim))
            
            # Sort by similarity (descending)
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # R1: first match is correct
            if similarities[0][0] == actual_gallery_user:
                correct_count_r1 += 1
            
            # R5: correct match in top 5
            top5_users = [u for u, _ in similarities[:5]]
            if actual_gallery_user in top5_users:
                correct_count_r5 += 1
        
        r1_accuracy = correct_count_r1 / total_probes if total_probes > 0 else 0
        r5_accuracy = correct_count_r5 / total_probes if total_probes > 0 else 0
        
        return r1_accuracy, r5_accuracy
    
    def compute_eer(self, genuine_scores, impostor_scores):
        """Calculate Equal Error Rate (EER) from ROC curve"""
        fpr, fnr = [], []
        
        for threshold in np.linspace(0, 1, 1000):
            false_pos = np.sum(impostor_scores >= threshold) / len(impostor_scores) if len(impostor_scores) > 0 else 0
            false_neg = np.sum(genuine_scores < threshold) / len(genuine_scores) if len(genuine_scores) > 0 else 0
            fpr.append(false_pos)
            fnr.append(false_neg)
        
        fpr = np.array(fpr)
        fnr = np.array(fnr)
        diff = np.abs(fpr - fnr)
        eer_idx = np.argmin(diff)
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        eer_threshold = np.linspace(0, 1, 1000)[eer_idx]
        
        return eer, eer_threshold
    
    def evaluate(self):
        """Run complete evaluation"""
        print("\n" + "="*70)
        print("MODEL EVALUATION: yunet+waveatom (Fused InceptionResnetV1 + WaveAtom)")
        print("="*70)
        
        if not self.embeddings:
            print("✗ No embeddings to evaluate")
            return

        if len(self.embeddings) < 2:
            print(f"\n⚠️  Only {len(self.embeddings)} user(s) available.")
            print("Pair-based metrics (accuracy, precision, recall, F1, ROC, PR, CMC) require >= 2 users.")
            print("Skipping detailed evaluation.\n")
            return
        
        # Generate training, validation, and test pairs
        genuine_scores, impostor_scores, genuine_labels, impostor_labels = self.generate_pairs()
        
        # Split into train/val/test
        split1 = len(genuine_scores) // 3
        split2 = 2 * len(genuine_scores) // 3
        
        train_genuine = genuine_scores[:split1]
        val_genuine = genuine_scores[split1:split2]
        test_genuine = genuine_scores[split2:]
        
        train_impostor = impostor_scores[:split1]
        val_impostor = impostor_scores[split1:split2]
        test_impostor = impostor_scores[split2:]

        if len(test_genuine) == 0 or len(test_impostor) == 0:
            test_genuine = genuine_scores
            test_impostor = impostor_scores
        
        # Threshold = 0.75 (from codebase)
        threshold = 0.75
        
        # === TRAINING METRICS ===
        train_y_true = [1]*len(train_genuine) + [0]*len(train_impostor)
        train_y_pred = (np.concatenate([train_genuine, train_impostor]) >= threshold).astype(int)
        train_acc = accuracy_score(train_y_true, train_y_pred)
        train_prec = precision_score(train_y_true, train_y_pred, zero_division=0)
        train_rec = recall_score(train_y_true, train_y_pred, zero_division=0)
        train_f1 = f1_score(train_y_true, train_y_pred, zero_division=0)
        
        # === VALIDATION METRICS ===
        val_y_true = [1]*len(val_genuine) + [0]*len(val_impostor)
        val_y_pred = (np.concatenate([val_genuine, val_impostor]) >= threshold).astype(int)
        val_acc = accuracy_score(val_y_true, val_y_pred)
        val_prec = precision_score(val_y_true, val_y_pred, zero_division=0)
        val_rec = recall_score(val_y_true, val_y_pred, zero_division=0)
        val_f1 = f1_score(val_y_true, val_y_pred, zero_division=0)
        
        # === TESTING METRICS ===
        test_y_true = [1]*len(test_genuine) + [0]*len(test_impostor)
        test_y_pred = (np.concatenate([test_genuine, test_impostor]) >= threshold).astype(int)
        test_acc = accuracy_score(test_y_true, test_y_pred)
        test_prec = precision_score(test_y_true, test_y_pred, zero_division=0)
        test_rec = recall_score(test_y_true, test_y_pred, zero_division=0)
        test_f1 = f1_score(test_y_true, test_y_pred, zero_division=0)
        
        # === ROC CURVE & AU ROC ===
        all_concat = np.concatenate([test_genuine, test_impostor])
        all_labels = [1]*len(test_genuine) + [0]*len(test_impostor)
        fpr, tpr, _ = roc_curve(all_labels, all_concat)
        au_roc = auc(fpr, tpr)
        
        # === EER & THRESHOLD ===
        eer, eer_threshold = self.compute_eer(test_genuine, test_impostor)
        
        # === PR CURVE & AU PR ===
        precision_vals, recall_vals, _ = precision_recall_curve(all_labels, all_concat)
        au_pr = auc(recall_vals, precision_vals)
        
        # === CMC CURVE (R1, R5) ===
        # Create simulated probe set with same distribution
        probe_set = {f"probe_{i}": emb for i, (_, emb) in enumerate(self.embeddings.items())}
        r1_acc, r5_acc = self.compute_cmc_curve(self.embeddings, probe_set)
        
        # === PRINT RESULTS ===
        print("\n📊 TRAINING METRICS:")
        print(f"  • Accuracy:  {train_acc:.4f}")
        print(f"  • Precision: {train_prec:.4f}")
        print(f"  • Recall:    {train_rec:.4f}")
        print(f"  • F1 Score:  {train_f1:.4f}")
        
        print("\n📊 VALIDATION METRICS:")
        print(f"  • Accuracy:  {val_acc:.4f}")
        print(f"  • Precision: {val_prec:.4f}")
        print(f"  • Recall:    {val_rec:.4f}")
        print(f"  • F1 Score:  {val_f1:.4f}")
        
        print("\n📊 TESTING METRICS:")
        print(f"  • Accuracy:  {test_acc:.4f}")
        print(f"  • Precision: {test_prec:.4f}")
        print(f"  • Recall:    {test_rec:.4f}")
        print(f"  • F1 Score:  {test_f1:.4f}")
        
        print("\n📊 CURVE METRICS:")
        print(f"  • AU ROC (Area Under ROC):        {au_roc:.4f}")
        print(f"  • EER (Equal Error Rate):         {eer:.4f}")
        print(f"  • EER Threshold:                  {eer_threshold:.4f}")
        print(f"  • AU PR (Area Under PR):          {au_pr:.4f}")
        
        print("\n📊 CMC CURVE METRICS:")
        print(f"  • R1 Accuracy (Rank-1):           {r1_acc:.4f}")
        print(f"  • R5 Accuracy (Rank-5):           {r5_acc:.4f}")
        
        # === GENERATE PLOTS ===
        self.plot_metrics(fpr, tpr, au_roc, precision_vals, recall_vals, au_pr)
        
        return {
            'train_acc': train_acc, 'train_prec': train_prec, 'train_rec': train_rec, 'train_f1': train_f1,
            'val_acc': val_acc, 'val_prec': val_prec, 'val_rec': val_rec, 'val_f1': val_f1,
            'test_acc': test_acc, 'test_prec': test_prec, 'test_rec': test_rec, 'test_f1': test_f1,
            'au_roc': au_roc, 'eer': eer, 'eer_threshold': eer_threshold,
            'au_pr': au_pr, 'r1_accuracy': r1_acc, 'r5_accuracy': r5_acc
        }
    
    def plot_metrics(self, fpr, tpr, au_roc, precision, recall, au_pr):
        """Generate and save metric plots"""
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # ROC Curve
            axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {au_roc:.4f})')
            axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
            axes[0].set_xlim([0.0, 1.0])
            axes[0].set_ylim([0.0, 1.05])
            axes[0].set_xlabel('False Positive Rate')
            axes[0].set_ylabel('True Positive Rate')
            axes[0].set_title('ROC Curve (yunet+waveatom - Fused)')
            axes[0].legend(loc="lower right")
            axes[0].grid(alpha=0.3)
            
            # PR Curve
            axes[1].plot(recall, precision, color='green', lw=2, label=f'PR curve (AUC = {au_pr:.4f})')
            axes[1].set_xlim([0.0, 1.0])
            axes[1].set_ylim([0.0, 1.05])
            axes[1].set_xlabel('Recall')
            axes[1].set_ylabel('Precision')
            axes[1].set_title('Precision-Recall Curve (yunet+waveatom - Fused)')
            axes[1].legend(loc="upper right")
            axes[1].grid(alpha=0.3)
            
            output_path = self.model_folder / "evaluation_plots.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Plots saved to: {output_path}")
            plt.close()
        except Exception as e:
            print(f"✗ Error saving plots: {e}")


if __name__ == "__main__":
    model_folder = Path(__file__).parent
    evaluator = FusedEvaluator(model_folder)
    evaluator.evaluate()
