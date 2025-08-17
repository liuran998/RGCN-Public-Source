# RGCN Link Prediction Project

This project implements Relational Graph Convolutional Networks (RGCN) for link prediction on knowledge graphs, specifically designed for the UMLS dataset. The project is organized into modular components for better maintainability and extensibility.

## Project Structure

```
RGCN_StandAlone/
├── main.py              # Main execution script
├── config.py            # Configuration and argument parsing
├── model.py             # RGCN model and DistMult predictor
├── dataloader.py        # Data loading and preprocessing
├── train.py             # Training functions and trainer class
├── evaluate.py          # Evaluation functions
├── utils.py             # Utility functions
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── checkpoints/        # Directory for saved models (created automatically)
```

## Features

- **Modular Design**: Clean separation of concerns with dedicated modules for each component
- **RGCN Implementation**: Uses DGL's built-in RGCN layers with configurable architecture
- **DistMult Scoring**: Implements DistMult scoring function for link prediction
- **Minibatch Training**: Efficient training with negative sampling
- **Comprehensive Evaluation**: Supports both head and tail corruption evaluation
- **Checkpointing**: Automatic model saving and loading
- **Configurable**: Extensive command-line arguments for hyperparameter tuning

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Training

```bash
python main.py --data-path data/UMLS --n-epochs 100 --batch-size 128
```

### Advanced Training with Custom Parameters

```bash
python main.py \
    --data-path data/UMLS \
    --h-dim 200 \
    --n-bases 8 \
    --n-layers 3 \
    --dropout 0.1 \
    --lr 0.001 \
    --n-epochs 200 \
    --batch-size 256 \
    --gpu 0 \
    --use-self-loop \
    --layer-norm
```

### Command Line Arguments

#### Data Arguments
- `--data-path`: Path to UMLS dataset directory (default: "data/UMLS")

#### Model Architecture
- `--h-dim`: Hidden dimension (default: 100)
- `--n-bases`: Number of bases for basis decomposition (default: 4)
- `--n-layers`: Number of RGCN layers (default: 2)
- `--dropout`: Dropout rate (default: 0.0)
- `--use-self-loop`: Use self loops in RGCN layers
- `--layer-norm`: Use layer normalization

#### Training Parameters
- `--lr`: Learning rate (default: 0.001)
- `--n-epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 128)
- `--margin`: Margin for ranking loss (default: 1.0)
- `--num-neg`: Number of negative samples per positive (default: 1)
- `--weight-decay`: Weight decay (default: 0.0)

#### Hardware
- `--gpu`: GPU device ID (-1 for CPU, default: -1)

#### Evaluation
- `--eval-interval`: Evaluation interval during training (default: 10)
- `--hits-k`: Hits@K values for evaluation (default: [1, 3, 10])

#### Output
- `--checkpoint-dir`: Directory to save checkpoints (default: "./checkpoints")
- `--log-dir`: Directory to save logs (default: "./logs")

## Data Format

The project expects the UMLS dataset in the following format:

```
data/UMLS/
├── entities.dict        # Entity to ID mapping
├── relations.dict       # Relation to ID mapping
├── train.txt           # Training triples
├── valid.txt           # Validation triples
└── test.txt            # Test triples
```

Each triple file should contain tab-separated values: `head_entity\trelation\ttail_entity`

## Model Architecture

### RGCN Model
- **Input Layer**: Entity embeddings + RGCN layer with ReLU activation
- **Hidden Layers**: RGCN layers with ReLU activation and optional dropout
- **Output Layer**: RGCN layer without activation (raw embeddings)

### DistMult Predictor
- **Scoring Function**: Computes (h * r) * t for triple scoring
- **Relation Embeddings**: Learnable relation representations

## Training Process

1. **Data Loading**: Load UMLS dataset and create DGL heterogeneous graph
2. **Model Creation**: Initialize RGCN model and DistMult predictor
3. **Training Loop**: 
   - Generate negative samples
   - Compute positive and negative scores
   - Apply margin ranking loss
   - Update model parameters
4. **Validation**: Evaluate on validation set every N epochs
5. **Checkpointing**: Save best model based on validation MRR
6. **Final Evaluation**: Load best model and evaluate on test set

## Evaluation Metrics

- **MRR (Mean Reciprocal Rank)**: Average of reciprocal ranks
- **Hits@K**: Proportion of correct predictions in top-K rankings
- **Filtered Setting**: Known positive triples are filtered out during evaluation

## Output Files

- **Checkpoints**: Best model saved in `checkpoints/` directory
- **Console Output**: Training progress, validation results, and final metrics

## Example Output

```
==================================================
LOADING DATA
==================================================
Loading entity and relation mappings...
Loaded 135 entities and 49 relations
Loading triples...
Train: 5216 triples
Valid: 652 triples
Test: 661 triples
Creating DGL graph...
Graph created with 135 entities

==================================================
CREATING MODEL
==================================================
Creating RGCN model: h_dim=100, n_bases=4, n_layers=2
Model parameters: 13,500
Predictor parameters: 4,900
Total parameters: 18,400

==================================================
STARTING TRAINING
==================================================
Starting training for 100 epochs...
Batch size: 128, Learning rate: 0.001
Hidden dim: 100, Bases: 4, Layers: 2, Dropout: 0.0
Epoch 000 | Loss: 0.6931 | Time: 2.3s
...
```

## Extending the Project

### Adding New Scoring Functions
1. Create new predictor class in `model.py`
2. Implement scoring logic
3. Update training loop in `train.py`

### Supporting New Datasets
1. Create new data loader class in `dataloader.py`
2. Implement dataset-specific loading logic
3. Update `main.py` to use new loader

### Adding New Evaluation Metrics
1. Implement metric computation in `evaluate.py`
2. Update evaluation functions to include new metrics
3. Modify output formatting as needed

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or hidden dimension
2. **Import Errors**: Ensure all dependencies are installed and Python path is correct
3. **Data Loading Errors**: Verify dataset format and file paths

### Performance Tips

1. **GPU Usage**: Use `--gpu 0` for GPU acceleration
2. **Batch Size**: Increase batch size for faster training (if memory allows)
3. **Evaluation Frequency**: Reduce `--eval-interval` for more frequent validation

## Citation

If you use this code in your research, please cite:

```bibtex
@article{schlichtkrull2018modeling,
  title={Modeling relational data with graph convolutional networks},
  author={Schlichtkrull, Michael and Kipf, Thomas N and Bloem, Peter and Berg, Rianne van den and Titov, Ivan and Welling, Max},
  journal={European semantic web conference},
  pages={593--607},
  year={2018},
  organization={Springer}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.
