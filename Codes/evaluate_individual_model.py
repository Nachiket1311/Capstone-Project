"""
Interactive Model Evaluation Script
Allows detailed evaluation of individual models with custom parameters
Run: python evaluate_individual_model.py
"""

import sys
import json
import os
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
import seaborn as sns

class DetailedModelEvaluator:
    """Detailed model evaluator with visualization"""
    
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.users_json_path = self.model_path / "database" / "users.json"
        self.embeddings = {}
        self.load_embeddings()
    
    def load_embeddings(self):
        """Load embeddings"""
        try:
            with open(self.users_json_path, 'r') as f:
                data = json.load(f)
            
            for user_name, user_data in data.items():
                if isinstance(user_data, (list, tuple)):
                    emb = np.array(user_data)
                    if len(emb) > 0:
                        norm = np.linalg.norm(emb)
                        if norm > 0 and len(emb) > 100:
                            emb = emb / norm
                        self.embeddings[user_name] = emb
            
            emb_dim = len(list(self.embeddings.values())[0]) if self.embeddings else 0
            print(f"\n✓ Loaded {len(self.embeddings)} embeddings")
            print(f"  • Dimension: {emb_dim}")
            print(f"  • Model: {self.model_name}")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    def cosine_similarity(self, v1, v2):
        """Cosine similarity"""
        v1, v2 = np.array(v1).flatten(), np.array(v2).flatten()
        if len(v1) != len(v2) or np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
            return 0.0
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    
    def generate_custom_pairs(self, n_genuine=200, n_impostor=400):
        """Generate custom pair counts"""
        users = list(self.embeddings.keys())
        genuine = []
        impostor = []
        
        # Genuine
        sampled = np.random.choice(users, min(n_genuine, len(users)), replace=False)
        for user in sampled:
            for _ in range(max(1, n_genuine // len(sampled))):
                genuine.append(self.cosine_similarity(
                    self.embeddings[user], 
                    self.embeddings[user]
                ))
        
        # Impostor
        count = 0
        while count < n_impostor:
            u1, u2 = np.random.choice(users, 2, replace=False)
            impostor.append(self.cosine_similarity(
                self.embeddings[u1],
                self.embeddings[u2]
            ))
            count += 1
        
        return np.array(genuine), np.array(impostor)
    
    def compute_eer_threshold(self, genuine, impostor):
        """Compute EER and optimal threshold"""
        fpr, fnr, thresholds = [], [], np.linspace(0, 1, 1000)
        
        for t in thresholds:
            fpr.append(np.sum(impostor >= t) / len(impostor))
            fnr.append(np.sum(genuine < t) / len(genuine))
        
        fpr, fnr = np.array(fpr), np.array(fnr)
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        
        return float(eer), float(thresholds[eer_idx])
    
    def generate_plots(self, genuine, impostor, test_y, test_scores, 
                      precision, recall, fpr, tpr, au_roc, au_pr):
        """Generate comprehensive plots"""
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: Score Distribution
        ax1 = plt.subplot(3, 3, 1)
        ax1.hist(genuine, bins=30, alpha=0.6, label='Genuine', color='green', edgecolor='black')
        ax1.hist(impostor, bins=30, alpha=0.6, label='Impostor', color='red', edgecolor='black')
        ax1.set_xlabel('Similarity Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Score Distribution: Genuine vs Impostor')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Plot 2: ROC Curve
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(fpr, tpr, color='blue', lw=2, label=f'ROC (AUC={au_roc:.4f})')
        ax2.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random')
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curve')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # Plot 3: PR Curve
        ax3 = plt.subplot(3, 3, 3)
        ax3.plot(recall, precision, color='purple', lw=2, label=f'PR (AUC={au_pr:.4f})')
        ax3.set_xlabel('Recall')
        ax3.set_ylabel('Precision')
        ax3.set_title('Precision-Recall Curve')
        ax3.legend()
        ax3.grid(alpha=0.3)
        
        # Plot 4: Cumulative Distribution
        ax4 = plt.subplot(3, 3, 4)
        gen_sorted = np.sort(genuine)[::-1]
        imp_sorted = np.sort(impostor)[::-1]
        ax4.plot(range(len(gen_sorted)), gen_sorted, label='Genuine (CMC)', color='green', linewidth=2)
        ax4.axhline(y=0.75, color='red', linestyle='--', label='Threshold (0.75)')
        ax4.set_xlabel('Rank')
        ax4.set_ylabel('Similarity Score')
        ax4.set_title('CMC-like Curve (Genuine Scores)')
        ax4.legend()
        ax4.grid(alpha=0.3)
        
        # Plot 5: Confusion Matrix
        ax5 = plt.subplot(3, 3, 5)
        threshold = 0.75
        predictions = (test_scores >= threshold).astype(int)
        cm = confusion_matrix(test_y, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax5, cbar=False)
        ax5.set_xlabel('Predicted')
        ax5.set_ylabel('True')
        ax5.set_title('Confusion Matrix (Threshold=0.75)')
        ax5.set_xticklabels(['Impostor', 'Genuine'])
        ax5.set_yticklabels(['Impostor', 'Genuine'])
        
        # Plot 6: Threshold Analysis
        ax6 = plt.subplot(3, 3, 6)
        thresholds = np.linspace(0, 1, 100)
        accuracies = []
        for t in thresholds:
            pred = (test_scores >= t).astype(int)
            acc = accuracy_score(test_y, pred)
            accuracies.append(acc)
        ax6.plot(thresholds, accuracies, color='orange', linewidth=2)
        ax6.axvline(x=0.75, color='red', linestyle='--', label='Current (0.75)')
        ax6.set_xlabel('Threshold')
        ax6.set_ylabel('Accuracy')
        ax6.set_title('Threshold vs Accuracy')
        ax6.legend()
        ax6.grid(alpha=0.3)
        
        # Plot 7: Metric Comparison
        ax7 = plt.subplot(3, 3, 7)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        acc = accuracy_score(test_y, predictions)
        prec = precision_score(test_y, predictions, zero_division=0)
        rec = recall_score(test_y, predictions, zero_division=0)
        f1 = f1_score(test_y, predictions, zero_division=0)
        values = [acc, prec, rec, f1]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        bars = ax7.bar(metrics, values, color=colors, edgecolor='black')
        ax7.set_ylabel('Score')
        ax7.set_title('Classification Metrics')
        ax7.set_ylim([0, 1.1])
        for bar, val in zip(bars, values):
            ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        ax7.grid(axis='y', alpha=0.3)
        
        # Plot 8: Score Statistics
        ax8 = plt.subplot(3, 3, 8)
        stats_text = f"""
        GENUINE SCORES:
        Mean: {np.mean(genuine):.4f}
        Std:  {np.std(genuine):.4f}
        Min:  {np.min(genuine):.4f}
        Max:  {np.max(genuine):.4f}
        
        IMPOSTOR SCORES:
        Mean: {np.mean(impostor):.4f}
        Std:  {np.std(impostor):.4f}
        Min:  {np.min(impostor):.4f}
        Max:  {np.max(impostor):.4f}
        """
        ax8.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                transform=ax8.transAxes, verticalalignment='center')
        ax8.axis('off')
        
        # Plot 9: Model Info
        ax9 = plt.subplot(3, 3, 9)
        info_text = f"""
        MODEL: {self.model_name}
        Users: {len(self.embeddings)}
        Embedding Dim: {len(list(self.embeddings.values())[0])}
        
        EVALUATION:
        Genuine Pairs: {len(genuine)}
        Impostor Pairs: {len(impostor)}
        Total: {len(genuine) + len(impostor)}
        """
        ax9.text(0.1, 0.5, info_text, fontsize=10, family='monospace',
                transform=ax9.transAxes, verticalalignment='center')
        ax9.axis('off')
        
        plt.tight_layout()
        output_path = self.model_path / f"evaluation_detailed_{self.model_name.replace(' ', '_')}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Plots saved: {output_path}")
        plt.close()
    
    def evaluate_detailed(self, n_genuine=200, n_impostor=400, threshold=0.75):
        """Run detailed evaluation"""
        print(f"\n{'='*70}")
        print(f"DETAILED EVALUATION: {self.model_name}".center(70))
        print(f"{'='*70}")
        
        if len(self.embeddings) < 2:
            print("✗ Need at least 2 users")
            return
        
        # Generate pairs
        print(f"\nGenerating pairs...")
        genuine, impostor = self.generate_custom_pairs(n_genuine, n_impostor)
        print(f"  ✓ Genuine pairs: {len(genuine)}")
        print(f"  ✓ Impostor pairs: {len(impostor)}")
        
        # Train/Val/Test split
        s1 = len(genuine) // 3
        s2 = 2 * len(genuine) // 3
        
        train_gen, val_gen, test_gen = genuine[:s1], genuine[s1:s2], genuine[s2:]
        train_imp, val_imp, test_imp = impostor[:s1], impostor[s1:s2], impostor[s2:]
        
        # Metrics for each set
        results = {}
        
        for set_name, (gen, imp) in [
            ("Training", (train_gen, train_imp)),
            ("Validation", (val_gen, val_imp)),
            ("Testing", (test_gen, test_imp))
        ]:
            y = [1]*len(gen) + [0]*len(imp)
            scores = np.concatenate([gen, imp])
            pred = (scores >= threshold).astype(int)
            
            acc = accuracy_score(y, pred)
            prec = precision_score(y, pred, zero_division=0)
            rec = recall_score(y, pred, zero_division=0)
            f1 = f1_score(y, pred, zero_division=0)
            
            results[set_name] = {
                'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1
            }
            
            print(f"\n{set_name}:")
            print(f"  Accuracy:  {acc:.4f}")
            print(f"  Precision: {prec:.4f}")
            print(f"  Recall:    {rec:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
        
        # ROC/PR on test set
        test_y = [1]*len(test_gen) + [0]*len(test_imp)
        test_scores = np.concatenate([test_gen, test_imp])
        
        fpr, tpr, _ = roc_curve(test_y, test_scores)
        au_roc = auc(fpr, tpr)
        
        prec_vals, rec_vals, _ = precision_recall_curve(test_y, test_scores)
        au_pr = auc(rec_vals, prec_vals)
        
        eer, eer_threshold = self.compute_eer_threshold(test_gen, test_imp)
        
        # CMC
        users = list(self.embeddings.keys())
        r1, r5 = 0, 0
        for _ in range(min(100, len(users))):
            probe_user = np.random.choice(users)
            probe_emb = self.embeddings[probe_user]
            sims = [(u, self.cosine_similarity(probe_emb, self.embeddings[u])) 
                   for u in users]
            sims.sort(key=lambda x: x[1], reverse=True)
            
            if sims[0][0] == probe_user:
                r1 += 1
            if any(u == probe_user for u, _ in sims[:5]):
                r5 += 1
        
        r1_acc = r1 / 100
        r5_acc = r5 / 100
        
        print(f"\nROC/PR Metrics:")
        print(f"  AU ROC:        {au_roc:.4f}")
        print(f"  AU PR:         {au_pr:.4f}")
        print(f"  EER:           {eer:.4f}")
        print(f"  EER Threshold: {eer_threshold:.4f}")
        
        print(f"\nCMC Metrics:")
        print(f"  R1 Accuracy:   {r1_acc:.4f}")
        print(f"  R5 Accuracy:   {r5_acc:.4f}")
        
        # Generate plots
        self.generate_plots(test_gen, test_imp, test_y, test_scores,
                          prec_vals, rec_vals, fpr, tpr, au_roc, au_pr)

def main():
    print("\n" + "="*70)
    print("INTERACTIVE MODEL EVALUATION".center(70))
    print("="*70)
    
    root_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    models = {
        "1": ("mtcnn - waveatom", root_dir / "mtcnn - waveatom"),
        "2": ("yunet", root_dir / "yunet"),
        "3": ("yunet+waveatom", root_dir / "yunet+waveatom"),
    }
    
    print("\nAvailable Models:")
    for key, (name, _) in models.items():
        print(f"  {key}. {name}")
    
    choice = input("\nSelect model (1-3): ").strip()
    
    if choice not in models:
        print("Invalid choice!")
        return
    
    model_name, model_path = models[choice]
    
    if not model_path.exists():
        print(f"✗ Model not found: {model_path}")
        return
    
    evaluator = DetailedModelEvaluator(model_path)
    
    # Get parameters
    print(f"\nEvaluation Parameters (press Enter for defaults):")
    try:
        n_gen = input("  Number of genuine pairs [200]: ").strip()
        n_gen = int(n_gen) if n_gen else 200
        
        n_imp = input("  Number of impostor pairs [400]: ").strip()
        n_imp = int(n_imp) if n_imp else 400
        
        threshold = input("  Classification threshold [0.75]: ").strip()
        threshold = float(threshold) if threshold else 0.75
    except ValueError:
        print("Invalid input, using defaults")
        n_gen, n_imp, threshold = 200, 400, 0.75
    
    # Run evaluation
    evaluator.evaluate_detailed(n_gen, n_imp, threshold)
    
    print(f"\n{'='*70}")
    print("Evaluation Complete!".center(70))
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
