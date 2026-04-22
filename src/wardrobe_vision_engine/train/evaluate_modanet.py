#!/usr/bin/env python3
"""
Evaluate the trained ModaNet segmentation model and extract per-class metrics.
"""

from ultralytics import YOLO
import pandas as pd
import json
import os
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_SEG_YAML, SEGMENT_RUNS_DIR

def main():
    # Load the trained model
    project_root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(project_root, "Seg_Models", "modanet_segmentation3", "weights", "best.pt")
    data_yaml = str(MODANET_SEG_YAML)
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    print(f"Model classes: {model.names}")
    print(f"\nRunning validation on dataset: {data_yaml}")
    print("This may take a few minutes...\n")
    
    # Run validation
    results = model.val(data=data_yaml, save_json=True, plots=True)
    
    # Get per-class metrics from results
    print("\n" + "="*80)
    print("PER-CLASS METRICS")
    print("="*80)
    
    # Extract per-class metrics
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\nOverall Metrics:")
        print(f"  Box mAP50: {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  Box mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        print(f"  Mask mAP50: {metrics.get('metrics/mAP50(M)', 'N/A'):.4f}")
        print(f"  Mask mAP50-95: {metrics.get('metrics/mAP50-95(M)', 'N/A'):.4f}")
    
    # Try to get per-class metrics from the results object
    try:
        # Check if there's a confusion matrix or per-class data
        if hasattr(results, 'confusion_matrix'):
            print("\nConfusion matrix available")
        
        # Try to access per-class metrics
        if hasattr(results, 'speed'):
            print(f"\nInference speed: {results.speed}")
            
    except Exception as e:
        print(f"Note: Could not extract all metrics: {e}")
    
    # Try to read from the JSON results file if it exists
    results_dir = str(SEGMENT_RUNS_DIR / "modanet_segmentation3")
    json_file = os.path.join(results_dir, "predictions.json")
    
    if os.path.exists(json_file):
        print(f"\nFound predictions JSON at: {json_file}")
        try:
            with open(json_file, 'r') as f:
                pred_data = json.load(f)
            print(f"Loaded {len(pred_data)} predictions")
        except Exception as e:
            print(f"Could not read JSON: {e}")
    
    # Alternative: Parse the results.csv to get per-class info
    csv_file = os.path.join(results_dir, "results.csv")
    if os.path.exists(csv_file):
        print(f"\nReading training results from: {csv_file}")
        df = pd.read_csv(csv_file)
        if len(df) > 0:
            last_row = df.iloc[-1]
            print(f"\nFinal Epoch ({int(last_row['epoch'])}):")
            print(f"  Box Precision: {last_row['metrics/precision(B)']:.4f}")
            print(f"  Box Recall: {last_row['metrics/recall(B)']:.4f}")
            print(f"  Box mAP50: {last_row['metrics/mAP50(B)']:.4f}")
            print(f"  Box mAP50-95: {last_row['metrics/mAP50-95(B)']:.4f}")
            print(f"  Mask Precision: {last_row['metrics/precision(M)']:.4f}")
            print(f"  Mask Recall: {last_row['metrics/recall(M)']:.4f}")
            print(f"  Mask mAP50: {last_row['metrics/mAP50(M)']:.4f}")
            print(f"  Mask mAP50-95: {last_row['metrics/mAP50-95(M)']:.4f}")
    
    print("\n" + "="*80)
    print("Note: For detailed per-class metrics, check the confusion matrix image")
    print(f"  at: {results_dir}/confusion_matrix.png")
    print(f"  and: {results_dir}/confusion_matrix_normalized.png")
    print("="*80)

if __name__ == "__main__":
    main()