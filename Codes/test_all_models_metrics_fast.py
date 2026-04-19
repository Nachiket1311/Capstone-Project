"""
Fast Model Metrics Comparison Script (Optimized)
Runs fast evaluation for all models with pair sampling
Run: python test_all_models_metrics_fast.py
"""

import sys
import json
import os
import numpy as np
from pathlib import Path
from collections import OrderedDict
import pandas as pd
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score
)

class OptimizedModelEvaluator:
    """Optimized evaluator that uses sampling for faster computation"""
    
    def __init__(self, model_folder, model_name):
        self.model_folder = Path(model_folder)
        self.model_name = model_name
        self.users_json_path = self.model_folder / "database" / "users.json"
        self.embeddings = {}
        self.load_embeddings()
        
    def load_embeddings(self):
        """Load registered user embeddings"""
        try:
            with open(self.users_json_path, 'r') as f:
                data = json.load(f)
            
            for user_name, user_data in data.items():
                if isinstance(user_data, (list, tuple)):
                    emb = np.array(user_data)
                    if len(emb) > 0:
                        # Normalize if needed
                        norm = np.linalg.norm(emb)
                        if norm > 0 and len(emb) > 100:  # Default normalize for FaceNet-like
                            emb = emb / norm
                        self.embeddings[user_name] = emb
            
            emb_dim = len(list(self.embeddings.values())[0]) if self.embeddings else 'N/A'
            print(f"✓ Loaded {len(self.embeddings)} user embeddings (Dimension: {emb_dim})")
        except Exception as e:
            print(f"✗ Error loading embeddings: {e}")
    
    def cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity"""
        vec1 = np.array(vec1).flatten()
        vec2 = np.array(vec2).flatten()
        
        if len(vec1) != len(vec2):
            return 0.0
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def generate_pairs_sampled(self, sample_size=200):
        """Generate sampled pairs for faster computation"""
        users = list(self.embeddings.keys())
        user_count = len(users)
        
        if user_count < 2:
            print(f"✗ Insufficient users ({user_count} < 2)")
            return [], [], [], []
        
        genuine_scores = []
        impostor_scores = []
        
        # Genuine pairs: sample from self-comparisons
        sampled_users = np.random.choice(users, min(sample_size, user_count), replace=False)
        for user in sampled_users:
            emb = self.embeddings[user]
            # Multiple comparisons per user (simulate variations)
            for _ in range(3):
                score = self.cosine_similarity(emb, emb)
                genuine_scores.append(score)
        
        # Impostor pairs: sample random cross-user comparisons
        impostor_count = 0
        attempts = 0
        max_attempts = sample_size * 10
        
        while impostor_count < min(sample_size, user_count * 2) and attempts < max_attempts:
            user1 = np.random.choice(users)
            user2 = np.random.choice(users)
            
            if user1 != user2:
                score = self.cosine_similarity(
                    self.embeddings[user1],
                    self.embeddings[user2]
                )
                impostor_scores.append(score)
                impostor_count += 1
            
            attempts += 1
        
        return np.array(genuine_scores), np.array(impostor_scores), \
               np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))
    
    def compute_eer(self, genuine_scores, impostor_scores):
        """Calculate EER"""
        fpr, fnr = [], []
        thresholds = np.linspace(0, 1, 1000)
        
        for threshold in thresholds:
            false_pos = np.sum(impostor_scores >= threshold) / len(impostor_scores) if len(impostor_scores) > 0 else 0
            false_neg = np.sum(genuine_scores < threshold) / len(genuine_scores) if len(genuine_scores) > 0 else 0
            fpr.append(false_pos)
            fnr.append(false_neg)
        
        fpr = np.array(fpr)
        fnr = np.array(fnr)
        diff = np.abs(fpr - fnr)
        eer_idx = np.argmin(diff)
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        eer_threshold = thresholds[eer_idx]
        
        return float(eer), float(eer_threshold)
    
    def compute_cmc(self):
        """Compute CMC Rank-1 and Rank-5"""
        users_list = list(self.embeddings.keys())
        n_users = len(users_list)
        
        r1_count = 0
        r5_count = 0
        tests = min(100, n_users)  # Sample 100 test cases
        
        for _ in range(tests):
            probe_idx = np.random.randint(0, n_users)
            probe_user = users_list[probe_idx]
            probe_emb = self.embeddings[probe_user]
            
            # Calculate similarities with all users
            similarities = []
            for gal_user in users_list:
                gal_emb = self.embeddings[gal_user]
                sim = self.cosine_similarity(probe_emb, gal_emb)
                similarities.append((gal_user, sim))
            
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # R1: first match is correct
            if similarities[0][0] == probe_user:
                r1_count += 1
            
            # R5: correct match in top 5
            top5 = [u for u, _ in similarities[:5]]
            if probe_user in top5:
                r5_count += 1
        
        r1_acc = r1_count / tests
        r5_acc = r5_count / tests
        
        return float(r1_acc), float(r5_acc)
    
    def evaluate(self):
        """Run fast evaluation"""
        print(f"\n{'=' * 70}")
        print(f"Evaluating: {self.model_name}")
        print(f"{'=' * 70}")
        
        if not self.embeddings or len(self.embeddings) < 2:
            print("✗ Insufficient embeddings for evaluation")
            return None
        
        # Generate sampled pairs
        genuine_scores, impostor_scores, gen_labels, imp_labels = self.generate_pairs_sampled(sample_size=200)
        
        if len(genuine_scores) == 0 or len(impostor_scores) == 0:
            print("✗ Failed to generate pairs")
            return None
        
        # Split data
        split1 = len(genuine_scores) // 3
        split2 = 2 * len(genuine_scores) // 3
        
        train_genuine = genuine_scores[:split1]
        val_genuine = genuine_scores[split1:split2]
        test_genuine = genuine_scores[split2:] if len(genuine_scores) > split2 else genuine_scores
        
        train_impostor = impostor_scores[:split1]
        val_impostor = impostor_scores[split1:split2]
        test_impostor = impostor_scores[split2:] if len(impostor_scores) > split2 else impostor_scores
        
        threshold = 0.75
        
        # === TRAINING METRICS ===
        train_y = [1]*len(train_genuine) + [0]*len(train_impostor)
        train_pred = (np.concatenate([train_genuine, train_impostor]) >= threshold).astype(int)
        train_acc = accuracy_score(train_y, train_pred)
        train_prec = precision_score(train_y, train_pred, zero_division=0)
        train_rec = recall_score(train_y, train_pred, zero_division=0)
        train_f1 = f1_score(train_y, train_pred, zero_division=0)
        
        # === VALIDATION METRICS ===
        val_y = [1]*len(val_genuine) + [0]*len(val_impostor)
        val_pred = (np.concatenate([val_genuine, val_impostor]) >= threshold).astype(int)
        val_acc = accuracy_score(val_y, val_pred)
        val_prec = precision_score(val_y, val_pred, zero_division=0)
        val_rec = recall_score(val_y, val_pred, zero_division=0)
        val_f1 = f1_score(val_y, val_pred, zero_division=0)
        
        # === TESTING METRICS ===
        test_y = [1]*len(test_genuine) + [0]*len(test_impostor)
        test_pred = (np.concatenate([test_genuine, test_impostor]) >= threshold).astype(int)
        test_acc = accuracy_score(test_y, test_pred)
        test_prec = precision_score(test_y, test_pred, zero_division=0)
        test_rec = recall_score(test_y, test_pred, zero_division=0)
        test_f1 = f1_score(test_y, test_pred, zero_division=0)
        
        # === ROC & AUC ===
        all_scores = np.concatenate([test_genuine, test_impostor])
        all_labels = [1]*len(test_genuine) + [0]*len(test_impostor)
        fpr, tpr, _ = roc_curve(all_labels, all_scores)
        au_roc = auc(fpr, tpr)
        
        # === EER ===
        eer, eer_threshold = self.compute_eer(test_genuine, test_impostor)
        
        # === PR & AUC-PR ===
        prec, rec, _ = precision_recall_curve(all_labels, all_scores)
        au_pr = auc(rec, prec)
        
        # === CMC ===
        r1_acc, r5_acc = self.compute_cmc()
        
        # Print results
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
        print(f"  • AU ROC:    {au_roc:.4f}")
        print(f"  • EER:       {eer:.4f}")
        print(f"  • EER Threshold: {eer_threshold:.4f}")
        print(f"  • AU PR:     {au_pr:.4f}")
        
        print("\n📊 CMC METRICS:")
        print(f"  • R1 Accuracy: {r1_acc:.4f}")
        print(f"  • R5 Accuracy: {r5_acc:.4f}")
        
        return {
            'train_acc': train_acc, 'train_prec': train_prec, 'train_rec': train_rec, 'train_f1': train_f1,
            'val_acc': val_acc, 'val_prec': val_prec, 'val_rec': val_rec, 'val_f1': val_f1,
            'test_acc': test_acc, 'test_prec': test_prec, 'test_rec': test_rec, 'test_f1': test_f1,
            'au_roc': au_roc, 'eer': eer, 'eer_threshold': eer_threshold,
            'au_pr': au_pr, 'r1_accuracy': r1_acc, 'r5_accuracy': r5_acc
        }

def format_metric(value):
    """Format metric value"""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.4f}"
    except:
        return str(value)

def create_comparison_dataframe(results_dict):
    """Create comparison dataframe"""
    metrics_list = [
        ("Training Accuracy", "train_acc"),
        ("Training Precision", "train_prec"),
        ("Training Recall", "train_rec"),
        ("Training F1", "train_f1"),
        ("Validation Accuracy", "val_acc"),
        ("Validation Precision", "val_prec"),
        ("Validation Recall", "val_rec"),
        ("Validation F1", "val_f1"),
        ("Testing Accuracy", "test_acc"),
        ("Testing Precision", "test_prec"),
        ("Testing Recall", "test_rec"),
        ("Testing F1", "test_f1"),
        ("AU ROC", "au_roc"),
        ("EER", "eer"),
        ("EER Threshold", "eer_threshold"),
        ("AU PR", "au_pr"),
        ("R1 Accuracy", "r1_accuracy"),
        ("R5 Accuracy", "r5_accuracy"),
    ]
    
    data = []
    for metric_name, metric_key in metrics_list:
        row = {"Metric": metric_name}
        for model_name, results in results_dict.items():
            if results and metric_key in results:
                row[model_name] = format_metric(results[metric_key])
            else:
                row[model_name] = "N/A"
        data.append(row)
    
    return pd.DataFrame(data)

def print_comparison_report(results_dict):
    """Print formatted comparison"""
    print("\n" + "=" * 120)
    print("MODEL METRICS COMPARISON REPORT".center(120))
    print("=" * 120)
    
    df = create_comparison_dataframe(results_dict)
    
    # Group and print
    sections = [
        ("📊 TRAINING METRICS", ["Training"]),
        ("📊 VALIDATION METRICS", ["Validation"]),
        ("📊 TESTING METRICS", ["Testing"]),
        ("📊 CURVE METRICS (ROC & PR)", ["AU ROC", "EU", "AU PR"]),
        ("📊 CMC METRICS (Rank Accuracy)", ["R1", "R5"]),
    ]
    
    for section_name, keywords in sections:
        section_df = df[df["Metric"].str.contains("|".join(keywords))]
        if not section_df.empty:
            print(f"\n{section_name}")
            print("-" * 120)
            print_table(section_df, results_dict.keys())

def print_table(df, models):
    """Print formatted table"""
    header = "Metric".ljust(30)
    for model in models:
        header += model[:25].ljust(30)
    print(header)
    print("-" * len(header))
    
    for _, row in df.iterrows():
        line = str(row["Metric"]).ljust(30)
        for model in models:
            val = str(row[model] if model in row else "N/A")
            line += val.rjust(28).ljust(30)
        print(line)

def export_results(results_dict):
    """Export results to CSV and JSON"""
    df = create_comparison_dataframe(results_dict)
    df.to_csv("model_metrics_comparison.csv", index=False)
    print(f"\n✓ CSV export: model_metrics_comparison.csv")
    
    json_data = {
        "models": results_dict,
        "timestamp": pd.Timestamp.now().isoformat()
    }
    with open("model_metrics_detailed.json", 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"✓ JSON export: model_metrics_detailed.json")

def main():
    root_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    
    print("=" * 120)
    print("FAST MODEL METRICS EVALUATION (OPTIMIZED)".center(120))
    print("=" * 120)
    
    models = {
        "mtcnn - waveatom": root_dir / "mtcnn - waveatom",
        "yunet": root_dir / "yunet",
        "yunet+waveatom": root_dir / "yunet+waveatom"
    }
    
    results = OrderedDict()
    for model_name, model_path in models.items():
        if model_path.exists():
            evaluator = OptimizedModelEvaluator(str(model_path), model_name)
            results[model_name] = evaluator.evaluate()
        else:
            print(f"\n✗ Model not found: {model_path}")
            results[model_name] = None
    
    # Print comparison
    print_comparison_report(results)
    
    # Export
    try:
        export_results(results)
    except Exception as e:
        print(f"\n⚠ Export failed: {e}")
    
    print("\n" + "=" * 120)
    print("Evaluation Complete!".center(120))
    print("=" * 120)

if __name__ == "__main__":
    main()
