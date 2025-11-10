# Legal Clause Similarity Detection

## 📋 Overview
A deep learning project that detects **semantic similarity between legal clauses** using **Siamese Neural Networks (BiLSTM & CNN)**.  
It identifies clauses with similar legal meaning despite different wording — useful for legal document analysis and automation.

---

## Model Architectures

### BiLSTM Siamese Network
- 64 LSTM units, shared embeddings  
- Dropout regularization, L1 distance  
- Captures long-range dependencies  

### CNN Siamese Network
- Filter sizes (2, 3, 4), global max pooling  
- Concatenated multi-scale features  
- Fast and efficient pattern detection  

---

## Implementation

### Data Processing
- Text cleaning & normalization  
- Tokenization (vocab = 20,000)  
- Sequence padding (150 tokens)  
- Balanced pair generation  

### Training Setup
| Config | Value |
|--------|--------|
| Optimizer | Adam (lr=0.001) |
| Loss | Binary Crossentropy |
| Batch Size | 32 |
| Epochs | 15 (Early Stopping) |
| Regularization | Dropout, ReduceLROnPlateau |

---

## Evaluation Metrics
- Accuracy  
- Precision, Recall, F1-Score  
- ROC-AUC  
- Confusion Matrix  

---

## Quick Start
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
