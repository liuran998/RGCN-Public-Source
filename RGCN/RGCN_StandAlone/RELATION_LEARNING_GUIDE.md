# Relation Learning Guide for RGCN Project

## Overview

The RGCN project has been extended to support **both link prediction and relation learning** tasks. This guide explains the new capabilities and how to use them.

## What's New

### 1. **Dual Task Support**
- **Link Prediction**: Predict missing entities in triples (original functionality)
- **Relation Learning**: Predict relationships between two entities
- **Joint Training**: Train both tasks simultaneously for better performance

### 2. **New Model Components**
- **RelationPredictor**: MLP-based predictor for relation classification
- **JointTrainer**: Trainer that handles both tasks with combined loss
- **Enhanced DataLoader**: Supports relation prediction datasets

### 3. **Comprehensive Evaluation**
- Link prediction metrics: MRR, Hits@K
- Relation prediction metrics: Accuracy, Precision, Recall, F1
- Confidence scoring for relation predictions

## Task Modes

### Mode 1: Link Prediction Only (Original)
```bash
python main.py --task link_prediction --data-path ../data/Data/UMLS --n-epochs 100
```

**What it does:**
- Trains RGCN + DistMult for link prediction
- Predicts missing entities given (head, relation) or (relation, tail)
- Uses margin ranking loss with negative sampling

**Use case:** When you only need to predict missing entities in knowledge graphs.

### Mode 2: Relation Learning Only
```bash
python main.py --task relation_learning --data-path ../data/Data/UMLS --n-epochs 100
```

**What it does:**
- Trains RGCN + RelationPredictor for relation classification
- Predicts relationships between two entities
- Uses cross-entropy loss for multi-class classification

**Use case:** When you need to understand what relationship exists between two entities.

### Mode 3: Joint Training (Recommended)
```bash
python main.py --task joint --data-path ../data/Data/UMLS --n-epochs 100 --relation-loss-weight 0.5
```

**What it does:**
- Trains RGCN + DistMult + RelationPredictor simultaneously
- Combines both loss functions for better entity representations
- Balances link prediction and relation learning objectives

**Use case:** When you want the best of both worlds - improved entity embeddings that work well for both tasks.

## New Command Line Arguments

### Task Selection
- `--task`: Choose between `link_prediction`, `relation_learning`, or `joint`

### Relation Learning Parameters
- `--relation-loss-weight`: Weight for relation learning loss in joint training (default: 1.0)
- `--relation-hidden-dim`: Hidden dimension for relation predictor MLP (default: same as h_dim)

## Example Usage Scenarios

### Scenario 1: Knowledge Graph Completion
```bash
# Train for link prediction to complete missing entities
python main.py --task link_prediction \
    --data-path ../data/Data/UMLS \
    --h-dim 200 \
    --n-bases 8 \
    --n-epochs 200 \
    --batch-size 256
```

### Scenario 2: Relation Discovery
```bash
# Train for relation learning to discover relationships
python main.py --task relation_learning \
    --data-path ../data/Data/UMLS \
    --h-dim 150 \
    --n-layers 3 \
    --dropout 0.1 \
    --n-epochs 150
```

### Scenario 3: Multi-Task Learning
```bash
# Joint training for comprehensive knowledge graph understanding
python main.py --task joint \
    --data-path ../data/Data/UMLS \
    --h-dim 200 \
    --n-bases 8 \
    --n-layers 3 \
    --relation-loss-weight 0.7 \
    --n-epochs 300 \
    --batch-size 128
```

## Model Architecture

### Link Prediction Branch
```
Entity Embeddings → RGCN Layers → DistMult Scoring → Margin Ranking Loss
```

### Relation Learning Branch
```
Entity Embeddings → RGCN Layers → [h; t] Concatenation → MLP → Cross-Entropy Loss
```

### Joint Training
```
Combined Loss = Link Loss + α × Relation Loss
where α = relation_loss_weight
```

## Evaluation Metrics

### Link Prediction
- **MRR**: Mean Reciprocal Rank
- **Hits@K**: Proportion of correct predictions in top-K rankings
- **Head/Tail Corruption**: Evaluation by corrupting different parts of triples

### Relation Learning
- **Accuracy**: Overall prediction accuracy
- **Precision**: Precision for each relation type
- **Recall**: Recall for each relation type
- **F1 Score**: Harmonic mean of precision and recall
- **Confidence**: Model confidence in predictions

## Performance Comparison

Based on our tests with the UMLS dataset:

### Link Prediction Only
- Test MRR (tail): 0.3531
- Test MRR (head): 0.2107
- Average MRR: 0.2819

### Joint Training (2 epochs)
- Test MRR (tail): 0.3291
- Test MRR (head): 0.2357
- Relation Accuracy: 0.2526
- Combined Score: 0.4366

## Best Practices

### 1. **Choose the Right Task Mode**
- Use `link_prediction` if you only need entity completion
- Use `relation_learning` if you only need relationship discovery
- Use `joint` if you want comprehensive knowledge graph understanding

### 2. **Hyperparameter Tuning**
- **relation_loss_weight**: Start with 0.5, adjust based on task importance
- **relation_hidden_dim**: Usually same as h_dim, can be smaller for efficiency
- **batch_size**: Smaller batches work better for joint training

### 3. **Training Strategy**
- Joint training typically requires more epochs for convergence
- Monitor both loss components during training
- Use validation metrics to choose the best checkpoint

### 4. **Data Considerations**
- Ensure your dataset has sufficient relation diversity
- Balance between link prediction and relation learning samples
- Consider relation frequency distribution

## Advanced Features

### 1. **Custom Relation Predictor**
You can extend the `RelationPredictor` class to use different architectures:
- Attention mechanisms
- Graph neural networks
- Transformer-based models

### 2. **Multi-Relation Learning**
The system supports predicting multiple relation types simultaneously, making it suitable for complex knowledge graphs.

### 3. **Confidence Scoring**
Each relation prediction comes with a confidence score, useful for:
- Filtering low-confidence predictions
- Active learning scenarios
- Uncertainty quantification

## Troubleshooting

### Common Issues

1. **Low Relation Accuracy**
   - Increase `relation_loss_weight`
   - Use more training epochs
   - Check relation distribution in dataset

2. **Training Instability**
   - Reduce learning rate
   - Adjust batch size
   - Check loss weight balance

3. **Memory Issues**
   - Reduce hidden dimensions
   - Use smaller batch sizes
   - Enable gradient checkpointing

### Performance Tips

1. **GPU Usage**: Use `--gpu 0` for faster training
2. **Batch Size**: Start with 64-128, increase if memory allows
3. **Evaluation**: Use `--eval-interval 5` for frequent validation
4. **Checkpointing**: Models are automatically saved based on combined score

## Future Extensions

The modular design makes it easy to extend:

1. **New Scoring Functions**: Add different link prediction methods
2. **Advanced Relation Models**: Implement attention or transformer-based predictors
3. **Multi-Modal Learning**: Incorporate text or image features
4. **Active Learning**: Use confidence scores for sample selection

## Conclusion

The enhanced RGCN project now provides a comprehensive solution for knowledge graph understanding, supporting both traditional link prediction and the new relation learning task. The joint training approach often yields better results than training tasks separately, as it learns more robust entity representations that work well for multiple objectives.

Choose the task mode that best fits your use case, and experiment with hyperparameters to achieve optimal performance for your specific dataset and requirements.
