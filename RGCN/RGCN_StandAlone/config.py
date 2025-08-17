#!/usr/bin/env python3
"""
Configuration file for RGCN link prediction and relation learning project.
"""

import argparse

def get_args():
    """Get command line arguments."""
    parser = argparse.ArgumentParser(description="DGL RGCN for UMLS link prediction and relation learning")
    
    # Task selection
    parser.add_argument("--task", type=str, default="joint", choices=["link_prediction", "relation_learning", "joint"],
                       help="Task to perform: link_prediction, relation_learning, or joint")
    
    # Data arguments
    parser.add_argument("--data-path", type=str, default="data/UMLS", 
                       help="Path to UMLS dataset")
    
    # Model architecture arguments
    parser.add_argument("--h-dim", type=int, default=100, 
                       help="Hidden dimension")
    parser.add_argument("--n-bases", type=int, default=4, 
                       help="Number of bases")
    parser.add_argument("--n-layers", type=int, default=2, 
                       help="Number of layers")
    parser.add_argument("--dropout", type=float, default=0.0, 
                       help="Dropout rate")
    parser.add_argument("--use-self-loop", action="store_true", 
                       help="Use self loop")
    parser.add_argument("--layer-norm", action="store_true", 
                       help="Use layer normalization")
    
    # Training arguments
    parser.add_argument("--lr", type=float, default=0.001, 
                       help="Learning rate")
    parser.add_argument("--n-epochs", type=int, default=100, 
                       help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=128, 
                       help="Batch size")
    parser.add_argument("--margin", type=float, default=1.0, 
                       help="Margin for ranking loss")
    parser.add_argument("--num-neg", type=int, default=1, 
                       help="Number of negative samples")
    parser.add_argument("--weight-decay", type=float, default=0.0, 
                       help="Weight decay")
    
    # Relation learning specific arguments
    parser.add_argument("--relation-loss-weight", type=float, default=1.0,
                       help="Weight for relation learning loss in joint training")
    parser.add_argument("--relation-hidden-dim", type=int, default=None,
                       help="Hidden dimension for relation predictor MLP (default: h_dim)")
    
    # Top-K relation prediction arguments
    parser.add_argument("--top-k-values", type=int, nargs='+', default=[3, 5, 10],
                       help="K values for top-K relation prediction evaluation")
    parser.add_argument("--confidence-thresholds", type=float, nargs='+', default=[0.1, 0.3, 0.5],
                       help="Confidence thresholds for filtering relation predictions")
    
    # Uncertainty detection arguments
    parser.add_argument("--uncertainty-confidence-threshold", type=float, default=0.8,
                       help="Confidence threshold for uncertainty detection (default: 0.8)")
    parser.add_argument("--uncertainty-entropy-threshold", type=float, default=0.5,
                       help="Entropy threshold for uncertainty detection (default: 0.5)")
    parser.add_argument("--enable-uncertainty-detection", action="store_true",
                       help="Enable uncertainty detection in evaluation")
    parser.add_argument("--export-csv", action="store_true", default=True,
                       help="Export all predictions to CSV file (default: True)")
    
    # Hardware arguments
    parser.add_argument("--gpu", type=int, default=-1, 
                       help="GPU device ID")
    
    # Evaluation arguments
    parser.add_argument("--eval-interval", type=int, default=10, 
                       help="Evaluation interval during training")
    parser.add_argument("--hits-k", type=int, nargs='+', default=[1, 3, 10], 
                       help="Hits@K values for evaluation")
    
    # Output arguments
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints", 
                       help="Directory to save checkpoints")
    parser.add_argument("--log-dir", type=str, default="./logs", 
                       help="Directory to save logs")
    
    return parser.parse_args()

# Default configuration
DEFAULT_CONFIG = {
    'task': 'joint',
    'data_path': 'data/UMLS',
    'h_dim': 100,
    'n_bases': 4,
    'n_layers': 2,
    'dropout': 0.0,
    'use_self_loop': False,
    'layer_norm': False,
    'lr': 0.001,
    'n_epochs': 100,
    'batch_size': 128,
    'margin': 1.0,
    'num_neg': 1,
    'weight_decay': 0.0,
    'relation_loss_weight': 1.0,
    'relation_hidden_dim': None,
    'gpu': -1,
    'eval_interval': 10,
    'hits_k': [1, 3, 10],
    'checkpoint_dir': './checkpoints',
    'log_dir': './logs'
}
