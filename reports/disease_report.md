# Plant Disease Model - Evaluation Report

Trained at (UTC): 2026-10-22T11:56:31+00:00
Framework: PyTorch (torchvision MobileNetV2)
Dataset: `C:\Users\Manish Shaware\Downloads\archive (18)\Crop Diseases`
Architecture: MobileNetV2 (ImageNet weights) + Linear head
Input size: 224 x 224
Pre-processing: `torchvision: Resize(256) + CenterCrop(224) + ToTensor + Normalize(ImageNet mean/std)`
Trained in: 2457 seconds on cpu

## Dataset check

- Images found and used: 13324
- Exact duplicate files removed: 0
- Unreadable / corrupt files skipped: 0
- Classes: 17
- Limit per class (`--max-per-class`): none (all images used)

### Images per class

| Class | Images used |
| --- | --- |
| Corn___Common_Rust | 1192 |
| Corn___Gray_Leaf_Spot | 513 |
| Corn___Healthy | 1162 |
| Corn___Northern_Leaf_Blight | 985 |
| Potato___Early_Blight | 1000 |
| Potato___Healthy | 152 |
| Potato___Late_Blight | 1000 |
| Rice___Brown_Spot | 613 |
| Rice___Healthy | 1488 |
| Rice___Leaf_Blast | 977 |
| Rice___Neck_Blast | 1000 |
| Sugarcane_Bacterial Blight | 100 |
| Sugarcane_Healthy | 100 |
| Sugarcane_Red Rot | 100 |
| Wheat___Brown_Rust | 902 |
| Wheat___Healthy | 1116 |
| Wheat___Yellow_Rust | 924 |

## Split (no image appears in more than one set)

| Set | Images |
| --- | --- |
| train | 10662 |
| val | 1331 |
| test | 1331 |

## Measured test results

- **Test accuracy: 0.9346**
- **Test macro F1: 0.9171**
- Test weighted F1: 0.9343

These are real numbers produced by this run. They are not typed in by hand.

### Per-class results

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Corn___Common_Rust | 1.000 | 0.992 | 0.996 | 119 |
| Corn___Gray_Leaf_Spot | 0.778 | 0.961 | 0.860 | 51 |
| Corn___Healthy | 0.991 | 1.000 | 0.996 | 116 |
| Corn___Northern_Leaf_Blight | 0.966 | 0.867 | 0.914 | 98 |
| Potato___Early_Blight | 1.000 | 1.000 | 1.000 | 100 |
| Potato___Healthy | 0.652 | 1.000 | 0.789 | 15 |
| Potato___Late_Blight | 1.000 | 0.920 | 0.958 | 100 |
| Rice___Brown_Spot | 0.741 | 0.705 | 0.723 | 61 |
| Rice___Healthy | 0.861 | 0.960 | 0.908 | 149 |
| Rice___Leaf_Blast | 0.786 | 0.673 | 0.725 | 98 |
| Rice___Neck_Blast | 1.000 | 1.000 | 1.000 | 100 |
| Sugarcane_Bacterial Blight | 0.900 | 0.900 | 0.900 | 10 |
| Sugarcane_Healthy | 1.000 | 1.000 | 1.000 | 10 |
| Sugarcane_Red Rot | 0.818 | 0.900 | 0.857 | 10 |
| Wheat___Brown_Rust | 0.989 | 1.000 | 0.994 | 90 |
| Wheat___Healthy | 1.000 | 0.964 | 0.982 | 112 |
| Wheat___Yellow_Rust | 0.989 | 0.989 | 0.989 | 92 |

## Confusion matrix

Rows are the true class, columns are what the model predicted.

| true \ predicted | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **0** Corn___Common_Rust | 118 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **1** Corn___Gray_Leaf_Spot | 0 | 49 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **2** Corn___Healthy | 0 | 0 | 116 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **3** Corn___Northern_Leaf_Blight | 0 | 13 | 0 | 85 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **4** Potato___Early_Blight | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **5** Potato___Healthy | 0 | 0 | 0 | 0 | 0 | 15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **6** Potato___Late_Blight | 0 | 0 | 0 | 0 | 0 | 8 | 92 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **7** Rice___Brown_Spot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 43 | 4 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **8** Rice___Healthy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 143 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **9** Rice___Leaf_Blast | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 | 19 | 66 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **10** Rice___Neck_Blast | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 0 | 0 | 0 |
| **11** Sugarcane_Bacterial Blight | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 1 | 0 | 0 | 0 |
| **12** Sugarcane_Healthy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| **13** Sugarcane_Red Rot | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 9 | 0 | 0 | 0 |
| **14** Wheat___Brown_Rust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 90 | 0 | 0 |
| **15** Wheat___Healthy | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 108 | 1 |
| **16** Wheat___Yellow_Rust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 91 |

## Honest limitations

- The model can only output the classes it was trained on. For a leaf
  that is not one of them it still has to pick something, so the website
  warns when the confidence is low instead of pretending to be sure.
- Some classes have far fewer images than others, so their results are
  weaker. Check the per-class recall above.
- Photos taken in the field (uneven light, background clutter, several
  leaves) are harder than the dataset photos, so real-world accuracy will
  be lower than the test accuracy reported here.
- No pesticide names or doses are produced anywhere. Treatments must come
  from a qualified agriculture officer.
