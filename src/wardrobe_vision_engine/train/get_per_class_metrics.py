#!/usr/bin/env python3
"""
Extract per-class metrics from YOLO validation results.
This script will run a quick validation and extract per-class metrics.
"""

from ultralytics import YOLO
import pandas as pd
import os
from pathlib import Path
from wardrobe_vision_engine.core.config import MODANET_SEG_YAML, SEGMENT_RUNS_DIR

def main():
    import os
    project_root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(project_root, "Seg_Models", "modanet_segmentation3", "weights", "best.pt")
    data_yaml = str(MODANET_SEG_YAML)
    
    print("Loading model...")
    model = YOLO(model_path)
    
    print(f"Model classes: {model.names}\n")
    
    # Run validation with verbose output to capture per-class metrics
    print("Running validation (this will show per-class metrics in the output)...")
    print("="*80)
    
    results = model.val(data=data_yaml, verbose=True, plots=True)
    
    print("\n" + "="*80)
    print("PER-CLASS METRICS SUMMARY")
    print("="*80)
    
    # Try to access per-class metrics from results
    # YOLO stores per-class metrics in results.seg
    if hasattr(results, 'seg'):
        seg_results = results.seg
        if hasattr(seg_results, 'maps'):
            print("\nPer-class mAP50-95 (Mask):")
            for class_id, class_name in model.names.items():
                if class_id < len(seg_results.maps):
                    map_value = seg_results.maps[class_id]
                    print(f"  {class_name:15s} (ID {class_id:2d}): {map_value:.4f}")
    
    # Check results_dict for overall metrics
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\nOverall Metrics:")
        print(f"  Box mAP50: {metrics.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"  Mask mAP50: {metrics.get('metrics/mAP50(M)', 'N/A'):.4f}")
        print(f"  Mask mAP50-95: {metrics.get('metrics/mAP50-95(M)', 'N/A'):.4f}")
    
    print("\n" + "="*80)
    print("Note: Detailed per-class precision, recall, and mAP values")
    print("      are typically shown in the validation output above.")
    print("      Check the confusion matrix images for visual per-class metrics:")
    seg_results_dir = SEGMENT_RUNS_DIR / "modanet_segmentation3"
    print(f"      - {seg_results_dir}/confusion_matrix.png")
    print("="*80)

if __name__ == "__main__":
    main()



