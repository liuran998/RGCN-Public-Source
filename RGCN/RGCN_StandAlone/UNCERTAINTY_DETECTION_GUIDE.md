# Uncertainty Detection Guide for RGCN Relation Learning

## Overview

The RGCN system now includes **uncertainty detection** capabilities that can identify when the model is not confident about predicting a relation between two entities. This is particularly useful for detecting potential "no relation" scenarios and improving the quality of knowledge graph predictions.

## Key Concepts

### 1. Confidence vs. Entropy

- **Confidence**: The probability of the top-ranked relation prediction
- **Entropy**: A measure of uncertainty in the probability distribution
- **Inverse Correlation**: High confidence = Low entropy, Low confidence = High entropy

### 2. Uncertainty Detection

The system uses two thresholds to detect uncertain predictions:
- **Confidence Threshold** (default: 0.8): Minimum confidence for reliable predictions
- **Entropy Threshold** (default: 0.5): Maximum entropy for reliable predictions

## Mathematical Foundation

### Entropy Calculation

Entropy is calculated using Shannon's Information Entropy formula:

```
H(p) = -Σ(pᵢ × log(pᵢ))
```

Where:
- `pᵢ` = probability of each relation class
- `log` = natural logarithm
- `Σ` = sum over all relation classes

### Example

**High Confidence (Low Entropy):**
```
Probabilities: [0.95, 0.03, 0.02]
Entropy = -(0.95×log(0.95) + 0.03×log(0.03) + 0.02×log(0.02)) ≈ 0.23
```

**Low Confidence (High Entropy):**
```
Probabilities: [0.34, 0.33, 0.33]
Entropy = -(0.34×log(0.34) + 0.33×log(0.33) + 0.33×log(0.33)) ≈ 1.10
```

## Usage

### 1. Command Line Arguments

```bash
# Enable uncertainty detection
python main.py --task joint --enable-uncertainty-detection

# Customize thresholds
python main.py --task joint --enable-uncertainty-detection \
    --uncertainty-confidence-threshold 0.9 \
    --uncertainty-entropy-threshold 0.3
```

### 2. Programmatic Usage

```python
from model import create_relation_predictor

# Create relation predictor
relation_predictor = create_relation_predictor(num_rels=46, emb_dim=100)

# Get uncertainty metrics
uncertainty = relation_predictor.get_prediction_uncertainty(head_emb, tail_emb)
print(f"Confidence: {uncertainty['confidence']:.4f}")
print(f"Entropy: {uncertainty['entropy']:.4f}")
print(f"Is uncertain: {uncertainty['is_uncertain']}")

# Predict with uncertainty detection
predicted_rels, confidences, is_uncertain, entropy = \
    relation_predictor.predict_relations_with_uncertainty(
        head_emb, tail_emb, 
        confidence_threshold=0.8, 
        entropy_threshold=0.5
    )
```

## Evaluation Functions

### 1. `evaluate_relation_prediction_with_uncertainty()`

Comprehensive evaluation that includes uncertainty metrics:

```python
results = evaluate_relation_prediction_with_uncertainty(
    model, relation_predictor, g, test_triples,
    entity2id, rel2id, device, num_samples=100,
    confidence_threshold=0.8, entropy_threshold=0.5
)
```

**Returns:**
- `total_samples`: Total number of test samples
- `confident_predictions`: Number of confident predictions
- `uncertain_predictions`: Number of uncertain predictions
- `uncertainty_rate`: Percentage of uncertain predictions
- `overall_accuracy`: Accuracy across all predictions
- `confident_accuracy`: Accuracy of only confident predictions
- `average_confidence`: Mean confidence score
- `average_entropy`: Mean entropy score
- `average_margin`: Mean margin between top predictions

### 2. `print_uncertainty_evaluation_results()`

Formatted output of uncertainty evaluation:

```python
print_uncertainty_evaluation_results(results, id2rel)
```

**Shows:**
- Summary statistics
- Example predictions with confidence/entropy
- Uncertainty distribution analysis
- Confidence and entropy ranges

## Demo Scripts

### 1. `demo_uncertainty.py`

Basic uncertainty detection demonstration:
```bash
python demo_uncertainty.py --data-path ../data/Data/UMLS --h-dim 50
```

### 2. `demo_comprehensive.py`

Full feature demonstration:
```bash
python demo_comprehensive.py --data-path ../data/Data/UMLS --h-dim 50
```

**Features:**
- Top-K relation prediction
- Uncertainty detection
- Probability distribution analysis
- Threshold analysis
- Confidence scoring

## Interpretation

### Confidence Levels

- **0.9 - 1.0**: Very High Confidence
- **0.8 - 0.9**: High Confidence
- **0.7 - 0.8**: Medium Confidence
- **0.5 - 0.7**: Low Confidence
- **0.0 - 0.5**: Very Low Confidence

### Entropy Levels

- **0.0 - 0.3**: Very Low Uncertainty
- **0.3 - 0.5**: Low Uncertainty
- **0.5 - 0.7**: Medium Uncertainty
- **0.7 - 1.0**: High Uncertainty
- **1.0+**: Very High Uncertainty

### Uncertainty Classification

```
Confident Prediction:
- Confidence > 0.8 AND Entropy < 0.5
- Model is sure about the relationship

Uncertain Prediction:
- Confidence < 0.8 OR Entropy > 0.5
- Model is unsure (possible "no relation")
```

## Practical Applications

### 1. Knowledge Graph Completion

```python
# Only add high-confidence predictions
if not is_uncertain:
    knowledge_graph.add_relation(head, predicted_relation, tail, confidence)
else:
    # Flag for human review
    review_queue.add((head, tail, confidence, entropy))
```

### 2. Quality Control

```python
# Filter predictions by quality
high_quality = [pred for pred in predictions if pred['confidence'] > 0.9]
medium_quality = [pred for pred in predictions if 0.7 < pred['confidence'] <= 0.9]
low_quality = [pred for pred in predictions if pred['confidence'] <= 0.7]
```

### 3. Active Learning

```python
# Focus training on uncertain cases
uncertain_samples = [sample for sample in samples if sample['is_uncertain']]
model.train_on_uncertain_samples(uncertain_samples)
```

### 4. Confidence Scoring

```python
# Provide reliability metrics
for prediction in predictions:
    if prediction['is_uncertain']:
        print(f"UNCERTAIN: {prediction['relation']} (confidence: {prediction['confidence']:.3f})")
    else:
        print(f"CONFIDENT: {prediction['relation']} (confidence: {prediction['confidence']:.3f})")
```

## Best Practices

### 1. Threshold Selection

- **Conservative**: `confidence_threshold=0.9, entropy_threshold=0.3`
  - Fewer predictions, higher quality
  - Good for production systems

- **Balanced**: `confidence_threshold=0.8, entropy_threshold=0.5`
  - Default settings
  - Good balance of quality and coverage

- **Aggressive**: `confidence_threshold=0.7, entropy_threshold=0.7`
  - More predictions, lower quality
  - Good for exploration and research

### 2. Evaluation Strategy

1. **Start with default thresholds**
2. **Analyze uncertainty distribution**
3. **Adjust thresholds based on requirements**
4. **Monitor confident vs. uncertain rates**
5. **Validate quality of confident predictions**

### 3. Integration Workflow

```
1. Run uncertainty detection evaluation
2. Analyze uncertainty rate and distribution
3. Set appropriate thresholds for your use case
4. Integrate into prediction pipeline
5. Monitor and adjust as needed
```

## Troubleshooting

### Common Issues

1. **All predictions are uncertain**
   - Lower confidence threshold
   - Increase entropy threshold
   - Check model training quality

2. **No uncertain predictions**
   - Raise confidence threshold
   - Lower entropy threshold
   - Verify threshold logic

3. **High uncertainty rate**
   - Model may need more training
   - Check data quality
   - Consider ensemble methods

### Debug Information

Enable debug output to see detailed metrics:
```python
uncertainty = relation_predictor.get_prediction_uncertainty(head_emb, tail_emb)
print(f"Debug: {uncertainty}")
```

## Conclusion

The uncertainty detection system provides a robust way to:
- **Identify reliable predictions** for knowledge graph completion
- **Detect potential "no relation" scenarios**
- **Provide confidence scores** for all predictions
- **Enable quality control** in production systems
- **Support active learning** strategies

By combining confidence and entropy metrics, the system can distinguish between clear relationships and uncertain cases, making it much more practical for real-world knowledge graph applications.
