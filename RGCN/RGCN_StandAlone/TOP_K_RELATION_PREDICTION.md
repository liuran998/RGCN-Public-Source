# Top-K Relation Prediction with Confidence Thresholds

## Overview

The RGCN project now supports **top-K relation prediction** with **confidence thresholds**, addressing the real-world complexity where entities can have multiple potential relationships. This enhancement provides a more nuanced and practical approach to relation learning.

## What Problem Does This Solve?

### Traditional Single-Relation Prediction
- **Input**: Two entities (head, tail)
- **Output**: Single predicted relation
- **Limitation**: Cannot handle multiple possible relations

### Real-World Multi-Relation Scenarios
```
Entity A: "John Smith"
Entity B: "Harvard University"

Possible Relations:
1. graduated_from (high confidence: 0.85)
2. works_at (medium confidence: 0.45)  
3. donated_to (low confidence: 0.12)
4. lives_near (low confidence: 0.08)
```

### Top-K Solution
- **Input**: Two entities (head, tail)
- **Output**: Top-K most likely relations with confidence scores
- **Filtering**: Apply confidence threshold to get reliable predictions

## New Functionality

### 1. **Top-K Relation Prediction**
```python
# Predict top-5 relations
top_k_rels, top_k_confs, filtered_rels, filtered_confs = \
    relation_predictor.predict_top_k_relations(head_emb, tail_emb, k=5, confidence_threshold=0.3)
```

### 2. **Confidence-Based Filtering**
```python
# Get all relations above threshold
rel_ids, confidences = relation_predictor.predict_relations_with_threshold(
    head_emb, tail_emb, confidence_threshold=0.5
)
```

### 3. **Full Probability Distribution**
```python
# Get probabilities for all relations
rel_ids, probabilities = relation_predictor.get_relation_probabilities(head_emb, tail_emb)
```

## Command Line Usage

### Basic Top-K Evaluation
```bash
# Evaluate with default K values and thresholds
python main.py --task joint --data-path ../data/Data/UMLS --n-epochs 10

# Custom K values and thresholds
python main.py --task joint \
    --data-path ../data/Data/UMLS \
    --n-epochs 10 \
    --top-k-values 3 5 7 10 \
    --confidence-thresholds 0.1 0.2 0.3 0.5 0.7
```

### Demonstration Script
```bash
# Run the demonstration
python demo_top_k.py --data-path ../data/Data/UMLS --h-dim 50
```

## Configuration Parameters

### Top-K Settings
- `--top-k-values`: List of K values to evaluate (default: [3, 5, 10])
- `--confidence-thresholds`: List of confidence thresholds (default: [0.1, 0.3, 0.5])

### Example Configurations
```python
# Conservative approach (high precision, low recall)
top_k_values = [3, 5]
confidence_thresholds = [0.7, 0.8, 0.9]

# Balanced approach (medium precision, medium recall)  
top_k_values = [3, 5, 10]
confidence_thresholds = [0.3, 0.5, 0.7]

# Aggressive approach (low precision, high recall)
top_k_values = [5, 10, 15]
confidence_thresholds = [0.1, 0.2, 0.3]
```

## Evaluation Metrics

### 1. **Top-K Accuracy**
- Percentage of cases where the true relation appears in top-K predictions
- **Formula**: `(cases with true relation in top-K) / (total cases)`

### 2. **Filtered Accuracy** 
- Percentage of cases where the true relation appears in filtered predictions
- **Formula**: `(cases with true relation above threshold) / (total cases)`

### 3. **Precision & Recall**
- **Precision**: Among filtered predictions, how many are correct?
- **Recall**: Among true relations, how many are captured by filtered predictions?

### 4. **Average Predictions per Sample**
- How many relations are predicted per entity pair after filtering
- Useful for understanding prediction density

## Example Output

```
=== Top-5 Relation Prediction Results ===
Confidence Threshold: 0.3
Top-5 Accuracy: 0.8500
Filtered Accuracy: 0.7200
Precision: 0.6800
Recall: 0.7200
F1 Score: 0.6990
Average Predictions per Sample: 1.45
Total Samples: 100
Top-5 Correct: 85
Filtered Correct: 72

Example Predictions (first 5 samples):
True | Top-K Predictions | Filtered Predictions
------------------------------------------------------------
  26 | [27 28 38 34 36]     | [27 28]              
  44 | [27 38 11 28 10]     | [27]                 
  16 | [31 27  0 11 28]     | [31]                 
  44 | [27  1  2  3  4]     | [27]                 
  28 | [27 38 36 34 10]     | [27]
```

## Use Cases

### 1. **Knowledge Graph Completion**
```python
# Find all possible relations between entities
relations, confidences = predictor.predict_relations_with_threshold(
    head_emb, tail_emb, confidence_threshold=0.5
)

# Use high-confidence predictions for KG completion
high_conf_relations = [(rel, conf) for rel, conf in zip(relations, confidences) if conf > 0.8]
```

### 2. **Relation Discovery**
```python
# Explore potential relationships
top_k_rels, top_k_confs, _, _ = predictor.predict_top_k_relations(
    head_emb, tail_emb, k=10, confidence_threshold=0.1
)

# Analyze relation patterns
for rel, conf in zip(top_k_rels, top_k_confs):
    print(f"Relation {rel}: {conf:.3f}")
```

### 3. **Uncertainty Quantification**
```python
# Get full probability distribution
rel_ids, probabilities = predictor.get_relation_probabilities(head_emb, tail_emb)

# Find most uncertain predictions
uncertainty = 1 - np.max(probabilities)
if uncertainty > 0.5:
    print("High uncertainty prediction - needs human review")
```

## Performance Analysis

### From Our Demo Results:

#### **Top-3 Relations**
- **Threshold 0.1**: Most predictions pass filter, high recall
- **Threshold 0.3**: Balanced precision/recall
- **Threshold 0.5**: High precision, lower recall

#### **Top-5 Relations**  
- **Threshold 0.1**: Captures more relations, lower precision
- **Threshold 0.3**: Good balance for most use cases
- **Threshold 0.5**: High confidence predictions only

#### **Top-10 Relations**
- **Threshold 0.1**: Comprehensive coverage, lowest precision
- **Threshold 0.3**: Good for exploration, moderate precision
- **Threshold 0.5**: High-quality predictions, limited coverage

## Best Practices

### 1. **Choose K Based on Use Case**
- **K=3-5**: For high-precision applications
- **K=5-10**: For balanced precision/recall
- **K=10+**: For exploratory analysis

### 2. **Set Confidence Thresholds Appropriately**
- **0.1-0.3**: High recall, lower precision
- **0.3-0.5**: Balanced approach (recommended)
- **0.5-0.7**: High precision, lower recall
- **0.7+**: Very high precision, limited coverage

### 3. **Monitor Metrics**
- Track both top-K accuracy and filtered accuracy
- Balance precision vs. recall based on application needs
- Consider average predictions per sample for efficiency

## Advanced Features

### 1. **Custom Confidence Thresholds**
```python
# Dynamic threshold based on prediction confidence
max_conf = np.max(probabilities)
if max_conf > 0.8:
    threshold = 0.5  # High confidence case
else:
    threshold = 0.2  # Low confidence case
```

### 2. **Relation Co-occurrence Analysis**
```python
# Analyze which relations commonly appear together
cooccurrence_matrix = analyze_relation_patterns(top_k_predictions)
```

### 3. **Active Learning Integration**
```python
# Use confidence scores for sample selection
uncertain_samples = find_low_confidence_predictions(predictions, threshold=0.3)
```

## Comparison with Other Approaches

### **Single Relation Prediction**
- ✅ Simple, fast
- ❌ Cannot handle multiple relations
- ❌ No confidence information

### **Multi-Label Classification**
- ✅ Handles multiple relations
- ❌ Complex training
- ❌ Harder to interpret

### **Top-K with Confidence Thresholds** ⭐
- ✅ Handles multiple relations
- ✅ Provides confidence scores
- ✅ Configurable precision/recall
- ✅ Easy to interpret
- ✅ Flexible filtering

## Summary

The top-K relation prediction system provides a **practical, interpretable, and flexible** solution for multi-relation scenarios in knowledge graphs. By combining:

1. **Top-K prediction** for comprehensive coverage
2. **Confidence thresholds** for quality control
3. **Multiple evaluation metrics** for performance analysis

You can now handle real-world complexity where entities have multiple potential relationships, while maintaining control over prediction quality through confidence-based filtering.

This approach strikes the right balance between **completeness** (finding all possible relations) and **precision** (ensuring high-quality predictions), making it suitable for production knowledge graph applications.
