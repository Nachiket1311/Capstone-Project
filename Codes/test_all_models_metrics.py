"""
Master Model Metrics Comparison Script
Runs evaluation for all models (mtcnn, yunet, yunet+waveatom) and 
generates comprehensive side-by-side metrics report.
Run: python test_all_models_metrics.py
"""

import sys
import json
import os
from pathlib import Path
from collections import OrderedDict
import pandas as pd

def run_model_evaluation(model_path, model_name):
    """
    Import and run the evaluation for a specific model
    Returns: dict with all metrics
    """
    print(f"\n{'=' * 70}")
    print(f"Evaluating: {model_name}")
    print(f"Location: {model_path}")
    print(f"{'=' * 70}")
    
    # Add model path to sys.path for imports
    sys.path.insert(0, str(model_path))
    
    try:
        # Import and run the evaluate_model module
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            f"evaluate_model_{model_name.replace(' ', '_')}",
            os.path.join(model_path, "evaluate_model.py")
        )
        evaluate_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluate_module)
        
        # Get the evaluator class
        if "waveatom" in model_name.lower() and "mtcnn" in model_name.lower():
            evaluator_class = evaluate_module.WaveAtomEvaluator
        elif "waveatom" in model_name.lower() and "yunet+" in model_name:
            evaluator_class = evaluate_module.YUNetWaveAtomEvaluator
        elif "yunet" in model_name.lower():
            evaluator_class = evaluate_module.YUNetEvaluator
        else:
            print(f"✗ Unknown evaluator for {model_name}")
            return None
        
        # Initialize and evaluate
        evaluator = evaluator_class(model_path)
        results = evaluator.evaluate()
        
        return results
    
    except Exception as e:
        print(f"✗ Error evaluating {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if str(model_path) in sys.path:
            sys.path.remove(str(model_path))

def format_metric(value, decimals=4):
    """Format metric value with proper decimals"""
    if value is None or (isinstance(value, float) and value != value):  # NaN check
        return "N/A"
    try:
        return f"{float(value):.{decimals}f}"
    except:
        return str(value)

def create_comparison_table(results_dict):
    """Create a pandas dataframe for comparison"""
    # Define metric categories and their keys
    metrics = {
        "Training Accuracy": "train_acc",
        "Training Precision": "train_prec",
        "Training Recall": "train_rec",
        "Training F1": "train_f1",
        "Validation Accuracy": "val_acc",
        "Validation Precision": "val_prec",
        "Validation Recall": "val_rec",
        "Validation F1": "val_f1",
        "Testing Accuracy": "test_acc",
        "Testing Precision": "test_prec",
        "Testing Recall": "test_rec",
        "Testing F1": "test_f1",
        "AU ROC": "au_roc",
        "EER": "eer",
        "EER Threshold": "eer_threshold",
        "AU PR": "au_pr",
        "R1 Accuracy": "r1_accuracy",
        "R5 Accuracy": "r5_accuracy",
    }
    
    data = []
    for metric_name, metric_key in metrics.items():
        row = {"Metric": metric_name}
        for model_name, results in results_dict.items():
            if results and metric_key in results:
                row[model_name] = format_metric(results[metric_key])
            else:
                row[model_name] = "N/A"
        data.append(row)
    
    return pd.DataFrame(data)

def print_comparison_report(results_dict):
    """Print formatted comparison report"""
    print("\n" + "=" * 100)
    print("MODEL METRICS COMPARISON REPORT".center(100))
    print("=" * 100)
    
    if not results_dict or all(v is None for v in results_dict.values()):
        print("✗ No results to compare!")
        return
    
    # Create comparison table
    df = create_comparison_table(results_dict)
    
    # Print sections
    print("\n" + "-" * 100)
    print("📊 TRAINING METRICS".ljust(100))
    print("-" * 100)
    training_metrics = df[df["Metric"].str.contains("Training|Validation|Testing")]
    print_dataframe(df[df["Metric"].str.contains("Training")])
    
    print("\n" + "-" * 100)
    print("📊 VALIDATION METRICS".ljust(100))
    print("-" * 100)
    print_dataframe(df[df["Metric"].str.contains("Validation")])
    
    print("\n" + "-" * 100)
    print("📊 TESTING METRICS".ljust(100))
    print("-" * 100)
    print_dataframe(df[df["Metric"].str.contains("Testing")])
    
    print("\n" + "-" * 100)
    print("📊 CURVE METRICS (ROC & PR)".ljust(100))
    print("-" * 100)
    print_dataframe(df[df["Metric"].str.contains("AU ROC|AU PR|EER")])
    
    print("\n" + "-" * 100)
    print("📊 CMC CURVE METRICS (Rank Accuracy)".ljust(100))
    print("-" * 100)
    print_dataframe(df[df["Metric"].str.contains("R1|R5")])
    
    # Summary statistics
    print_summary_statistics(df, results_dict)
    
    print("\n" + "=" * 100)

def print_dataframe(df):
    """Pretty print dataframe"""
    # Get model names
    cols = [col for col in df.columns if col != "Metric"]
    
    # Print header
    header = "Metric".ljust(35)
    for col in cols:
        header += col[:20].ljust(22)
    print(header)
    print("-" * len(header))
    
    # Print rows
    for _, row in df.iterrows():
        line = str(row["Metric"]).ljust(35)
        for col in cols:
            val = str(row[col])
            line += val.rjust(20).ljust(22)
        print(line)

def print_summary_statistics(df, results_dict):
    """Print summary statistics"""
    print("\n" + "-" * 100)
    print("📈 SUMMARY STATISTICS".ljust(100))
    print("-" * 100)
    
    # Find best performers for key metrics
    key_metrics = {
        "Testing Accuracy": "test_acc",
        "AU ROC": "au_roc",
        "AU PR": "au_pr",
        "R1 Accuracy": "r1_accuracy",
        "R5 Accuracy": "r5_accuracy",
        "EER (lower is better)": "eer"
    }
    
    for metric_name, metric_key in key_metrics.items():
        values = {}
        for model_name, results in results_dict.items():
            if results and metric_key in results:
                try:
                    values[model_name] = float(results[metric_key])
                except:
                    pass
        
        if values:
            if "lower" in metric_name:
                best_model = min(values, key=values.get)
            else:
                best_model = max(values, key=values.get)
            
            best_value = format_metric(values[best_model])
            print(f"  ✓ Best {metric_name:<30}: {best_model:<20} ({best_value})")

def export_to_csv(results_dict):
    """Export results to CSV"""
    df = create_comparison_table(results_dict)
    csv_path = Path("model_metrics_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Results exported to: {csv_path}")

def create_detailed_json_report(results_dict):
    """Create detailed JSON report"""
    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "models": results_dict
    }
    
    json_path = Path("model_metrics_detailed.json")
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"✓ Detailed report exported to: {json_path}")

def main():
    root_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    
    print("=" * 100)
    print("COMPREHENSIVE MODEL METRICS EVALUATION".center(100))
    print("=" * 100)
    
    # Define models to evaluate
    models = {
        "mtcnn - waveatom": root_dir / "mtcnn - waveatom",
        "yunet": root_dir / "yunet",
        "yunet+waveatom": root_dir / "yunet+waveatom"
    }
    
    # Evaluate each model
    results = OrderedDict()
    for model_name, model_path in models.items():
        if model_path.exists():
            results[model_name] = run_model_evaluation(str(model_path), model_name)
        else:
            print(f"\n✗ Model path not found: {model_path}")
            results[model_name] = None
    
    # Generate comparison report
    print_comparison_report(results)
    
    # Export results
    try:
        export_to_csv(results)
        create_detailed_json_report(results)
    except Exception as e:
        print(f"\n⚠ Could not export results: {e}")
    
    print("\n" + "=" * 100)
    print("Evaluation Complete!".center(100))
    print("=" * 100)
    print("\nGenerated Files:")
    print("  1. model_metrics_comparison.csv - CSV format for spreadsheet analysis")
    print("  2. model_metrics_detailed.json - Detailed JSON with all metrics")
    print("  3. Individual model visualizations in each model folder")
    print("\n" + "=" * 100)

if __name__ == "__main__":
    main()
