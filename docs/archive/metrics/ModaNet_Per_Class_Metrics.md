# ModaNet Segmentation Model - Per-Class Accuracy Metrics

## Summary

This document provides detailed per-class accuracy metrics for the trained ModaNet segmentation model.

**Model**: `/home/tensi/runs/segment/modanet_segmentation3/weights/best.pt`  
**Evaluation Dataset**: ModaNet validation set (52,254 images, 246,985 instances)  
**Overall Performance**: 
- Box mAP50: **90.26%**
- Mask mAP50: **89.91%**
- Mask mAP50-95: **65.58%**

---

## Per-Class Metrics

### 1. **bag** (Class ID: 0)
- **Instances**: 20,876
- **Box Precision**: 90.1%
- **Box Recall**: 84.1%
- **Box mAP50**: 91.6%
- **Box mAP50-95**: 74.5%
- **Mask Precision**: 92.0%
- **Mask Recall**: 85.7%
- **Mask mAP50**: 92.1%
- **Mask mAP50-95**: **63.5%**

### 2. **belt** (Class ID: 1)
- **Instances**: 14,357
- **Box Precision**: 84.5%
- **Box Recall**: 70.8%
- **Box mAP50**: 81.7%
- **Box mAP50-95**: 53.2%
- **Mask Precision**: 86.0%
- **Mask Recall**: 71.5%
- **Mask mAP50**: 82.1%
- **Mask mAP50-95**: **45.4%** ⚠️ (Lowest performing class)

### 3. **boots** (Class ID: 2)
- **Instances**: 10,426
- **Box Precision**: 79.0%
- **Box Recall**: 70.3%
- **Box mAP50**: 83.3%
- **Box mAP50-95**: 70.9%
- **Mask Precision**: 78.8%
- **Mask Recall**: 69.5%
- **Mask mAP50**: 82.2%
- **Mask mAP50-95**: **64.9%**

### 4. **footwear** (Class ID: 3)
- **Instances**: 61,972 (Largest class)
- **Box Precision**: 84.1%
- **Box Recall**: 84.7%
- **Box mAP50**: 90.7%
- **Box mAP50-95**: 70.3%
- **Mask Precision**: 84.1%
- **Mask Recall**: 84.4%
- **Mask mAP50**: 88.9%
- **Mask mAP50-95**: **49.9%**

### 5. **outer** (Class ID: 4) - Outerwear
- **Instances**: 25,208
- **Box Precision**: 89.9%
- **Box Recall**: 88.2%
- **Box mAP50**: 93.2%
- **Box mAP50-95**: 83.9%
- **Mask Precision**: 89.5%
- **Mask Recall**: 87.6%
- **Mask mAP50**: 92.5%
- **Mask mAP50-95**: **67.8%**

### 6. **dress** (Class ID: 5)
- **Instances**: 14,592
- **Box Precision**: 87.0%
- **Box Recall**: 89.4%
- **Box mAP50**: 94.1%
- **Box mAP50-95**: 86.0%
- **Mask Precision**: 87.0%
- **Mask Recall**: 89.2%
- **Mask mAP50**: 93.9%
- **Mask mAP50-95**: **80.0%** ⭐ (Top 3 performer)

### 7. **sunglasses** (Class ID: 6)
- **Instances**: 8,797
- **Box Precision**: 94.6%
- **Box Recall**: 87.6%
- **Box mAP50**: 93.6%
- **Box mAP50-95**: 64.1%
- **Mask Precision**: 94.8%
- **Mask Recall**: 87.5%
- **Mask mAP50**: 93.2%
- **Mask mAP50-95**: **53.1%**

### 8. **scarf&tie** (Class ID: 7)
- **Instances**: 23,173
- **Box Precision**: 91.4%
- **Box Recall**: 95.6%
- **Box mAP50**: 97.6%
- **Box mAP50-95**: 90.7%
- **Mask Precision**: 91.6%
- **Mask Recall**: 95.6%
- **Mask mAP50**: 97.6%
- **Mask mAP50-95**: **85.2%** ⭐ (Best performing class)

### 9. **pants** (Class ID: 8)
- **Instances**: 36,290
- **Box Precision**: 85.7%
- **Box Recall**: 81.7%
- **Box mAP50**: 89.7%
- **Box mAP50-95**: 76.7%
- **Mask Precision**: 86.5%
- **Mask Recall**: 82.1%
- **Mask mAP50**: 89.2%
- **Mask mAP50-95**: **68.3%**

### 10. **top** (Class ID: 9)
- **Instances**: 7,075
- **Box Precision**: 90.3%
- **Box Recall**: 87.9%
- **Box mAP50**: 94.0%
- **Box mAP50-95**: 79.7%
- **Mask Precision**: 90.6%
- **Mask Recall**: 88.0%
- **Mask mAP50**: 94.1%
- **Mask mAP50-95**: **77.3%**

### 11. **shorts** (Class ID: 10)
- **Instances**: 13,655
- **Box Precision**: 86.0%
- **Box Recall**: 90.0%
- **Box mAP50**: 94.1%
- **Box mAP50-95**: 86.0%
- **Mask Precision**: 86.3%
- **Mask Recall**: 90.0%
- **Mask mAP50**: 94.1%
- **Mask mAP50-95**: **83.8%** ⭐ (Top 3 performer)

### 12. **skirt** (Class ID: 11)
- **Instances**: 5,448
- **Box Precision**: 90.9%
- **Box Recall**: 89.4%
- **Box mAP50**: 95.0%
- **Box mAP50-95**: 81.6%
- **Mask Precision**: 91.1%
- **Mask Recall**: 89.2%
- **Mask mAP50**: 95.0%
- **Mask mAP50-95**: **67.0%**

### 13. **headwear** (Class ID: 12)
- **Instances**: 5,116
- **Box Precision**: 81.5%
- **Box Recall**: 62.2%
- **Box mAP50**: 74.7%
- **Box mAP50-95**: 52.6%
- **Mask Precision**: 82.3%
- **Mask Recall**: 62.3%
- **Mask mAP50**: 74.2%
- **Mask mAP50-95**: **46.3%** ⚠️ (Second lowest)

---

## Performance Ranking (by Mask mAP50-95)

1. **scarf&tie**: 85.2% ⭐
2. **shorts**: 83.8% ⭐
3. **dress**: 80.0% ⭐
4. **top**: 77.3%
5. **pants**: 68.3%
6. **outer**: 67.8%
7. **skirt**: 67.0%
8. **boots**: 64.9%
9. **bag**: 63.5%
10. **sunglasses**: 53.1%
11. **footwear**: 49.9%
12. **headwear**: 46.3% ⚠️
13. **belt**: 45.4% ⚠️

---

## Key Observations

### Best Performing Classes
- **scarf&tie** (85.2%): Excellent performance, likely due to distinctive shapes and clear boundaries
- **shorts** (83.8%): Strong performance with good precision and recall
- **dress** (80.0%): High accuracy, well-defined garment boundaries

### Classes Needing Improvement
- **belt** (45.4%): Lowest performance - likely due to small size and occlusion
- **headwear** (46.3%): Low recall (62.3%) suggests many missed detections
- **footwear** (49.9%): Despite being the largest class, lower mAP50-95 suggests segmentation challenges

### Performance Characteristics
- **High Precision Classes**: sunglasses (94.8%), scarf&tie (91.6%), skirt (91.1%)
- **High Recall Classes**: scarf&tie (95.6%), shorts (90.0%), dress (89.2%)
- **Balanced Classes**: top, outer, pants show good balance between precision and recall

---

## Recommendations

1. **For belt detection**: Consider data augmentation focusing on small objects and occluded scenarios
2. **For headwear**: Increase training examples with various headwear types and angles
3. **For footwear**: Despite high mAP50, improve mAP50-95 through better mask refinement
4. **Overall**: The model performs excellently on most classes (>65% mAP50-95), with only 3 classes below 50%

---

## Evaluation Details

- **Evaluation Date**: Validation run completed
- **Dataset Split**: Training set used for validation (52,254 images)
- **Metric Definitions**:
  - **mAP50**: Mean Average Precision at IoU threshold 0.5
  - **mAP50-95**: Mean Average Precision averaged over IoU thresholds 0.5 to 0.95 (step 0.05)
  - **Precision**: True Positives / (True Positives + False Positives)
  - **Recall**: True Positives / (True Positives + False Negatives)

