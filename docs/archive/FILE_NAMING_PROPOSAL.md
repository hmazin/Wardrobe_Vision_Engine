# File Naming Convention Proposal

## Current Inconsistencies

### Issues Found:
1. **Missing `.py` extensions**: 7 Python scripts lack `.py` extension
2. **Mixed naming conventions**: Mix of PascalCase, snake_case, and inconsistent patterns
3. **Typo**: `requirments.txt` should be `requirements.txt`
4. **Unclear categorization**: Hard to distinguish script types from names

## Proposed Naming Convention

### Principles:
1. **All Python scripts must have `.py` extension**
2. **Use `snake_case` for Python files** (Python PEP 8 standard)
3. **Use descriptive prefixes** to categorize scripts
4. **Keep names concise but clear**

### Proposed Renaming Map

#### Detection Scripts (Real-time Inference)
| Current Name | Proposed Name | Reason |
|-------------|---------------|--------|
| `TENSI_Yolo8.py` | `detect_basic.py` | Clear category, descriptive |
| `TENSI_Object_Identification` | `detect_object.py` | Consistent with pattern |
| `TENSI_Garment_Identification` | `detect_garment.py` | Clear purpose |
| `TENSI_Yolo8_Colors` | `detect_object_colors.py` | Descriptive |
| `TENSI_Yolo8Seg_Colors` | `detect_segmentation_colors.py` | Clear it's segmentation |
| `TENSI_TrainedYOLO` | `detect_custom.py` | Generic custom detection |

#### Training Scripts
| Current Name | Proposed Name | Reason |
|-------------|---------------|--------|
| `train_deepfashion2.py` | `train_deepfashion2.py` | ✅ Already good |
| `train_deepfashion2_V2` | `train_deepfashion2_v2.py` | Add extension, lowercase version |

#### Utility Scripts
| Current Name | Proposed Name | Reason |
|-------------|---------------|--------|
| `Show_list` | `show_classes.py` | Clear purpose, add extension |
| `fashion_mnist_camera.py` | `detect_fashion_mnist.py` | Consistent with detection prefix |

#### Data Conversion Scripts
| Current Name | Proposed Name | Reason |
|-------------|---------------|--------|
| `convert_deepfashion2_to_yolo.py` | ✅ Keep as is | Already good |
| `convert_modanet.py` | ✅ Keep as is | Already good |
| `clean_modanet_coco.py` | ✅ Keep as is | Already good |
| `link_modanet_images.py` | ✅ Keep as is | Already good |

#### Other Files
| Current Name | Proposed Name | Reason |
|-------------|---------------|--------|
| `requirments.txt` | `requirements.txt` | Fix typo |
| `gui_launcher.py` | ✅ Keep as is | Already good |
| `cleanup_corrupted_videos.py` | ✅ Keep as is | Already good |
| `convert_videos_to_teams.py` | ✅ Keep as is | Already good |

## Alternative Naming Scheme (If you want to keep TENSI prefix)

If you prefer to keep the `TENSI_` prefix for branding/identification:

| Current Name | Proposed Name |
|-------------|---------------|
| `TENSI_Yolo8.py` | `tensi_detect_basic.py` |
| `TENSI_Object_Identification` | `tensi_detect_object.py` |
| `TENSI_Garment_Identification` | `tensi_detect_garment.py` |
| `TENSI_Yolo8_Colors` | `tensi_detect_object_colors.py` |
| `TENSI_Yolo8Seg_Colors` | `tensi_detect_segmentation_colors.py` |
| `TENSI_TrainedYOLO` | `tensi_detect_custom.py` |

## Recommended Approach

I recommend **Option 1** (without TENSI prefix) because:
- ✅ More professional and standard
- ✅ Easier to understand for new contributors
- ✅ Better IDE support and autocomplete
- ✅ Follows Python naming conventions
- ✅ Clearer categorization

However, if `TENSI_` is important for your project identity, **Option 2** is also acceptable.

## Implementation Plan

### Step 1: Create Renaming Script
We'll create a script to:
1. Rename all files
2. Update references in `gui_launcher.py`
3. Update references in `README.md`
4. Create a backup/record of changes

### Step 2: Update References
Files that need updating:
- `gui_launcher.py` - Script definitions
- `README.md` - Documentation
- Any shell scripts or documentation

### Step 3: Test
- Verify GUI launcher works with new names
- Test script execution
- Check all references are updated

## File Organization (Optional Future Improvement)

Consider organizing into directories:

```
smart-fashion-detection/
├── scripts/
│   ├── detection/
│   │   ├── detect_basic.py
│   │   ├── detect_object.py
│   │   ├── detect_garment.py
│   │   ├── detect_object_colors.py
│   │   ├── detect_segmentation_colors.py
│   │   ├── detect_custom.py
│   │   └── detect_fashion_mnist.py
│   ├── training/
│   │   ├── train_deepfashion2.py
│   │   └── train_deepfashion2_v2.py
│   ├── conversion/
│   │   ├── convert_deepfashion2_to_yolo.py
│   │   ├── convert_modanet.py
│   │   ├── clean_modanet_coco.py
│   │   └── link_modanet_images.py
│   └── utilities/
│       ├── show_classes.py
│       ├── cleanup_corrupted_videos.py
│       └── convert_videos_to_teams.py
├── gui_launcher.py
├── requirements.txt
└── ...
```

This is optional and can be done later if desired.

## Summary

**Immediate Actions:**
1. Add `.py` extension to all Python scripts
2. Fix `requirments.txt` → `requirements.txt`
3. Standardize naming convention (choose Option 1 or 2)
4. Update all references

**Benefits:**
- ✅ Better IDE support
- ✅ Clearer code organization
- ✅ Easier maintenance
- ✅ Professional appearance
- ✅ Follows Python standards

