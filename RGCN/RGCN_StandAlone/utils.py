#!/usr/bin/env python3
"""
Utility functions for RGCN link prediction project.
"""

import numpy as np
import torch
import os
from tqdm import tqdm


def negative_sampling(pos_triples, num_entities, num_neg=1):
    """Generate negative samples by corrupting tail entities.
    
    Args:
        pos_triples: Positive triples array of shape (N, 3)
        num_entities: Total number of entities
        num_neg: Number of negative samples per positive triple
    
    Returns:
        Negative triples array of shape (N * num_neg, 3)
    """
    neg_triples = []
    for triple in pos_triples:
        for _ in range(num_neg):
            # Corrupt tail entity
            neg_tail = np.random.randint(0, num_entities)
            while neg_tail == triple[2]:  # Make sure it's different from positive
                neg_tail = np.random.randint(0, num_entities)
            neg_triples.append([triple[0], triple[1], neg_tail])
    return np.array(neg_triples, dtype=np.int64)


def create_directories(dirs):
    """Create directories if they don't exist.
    
    Args:
        dirs: List of directory paths to create
    """
    for dir_path in dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")


def get_device(gpu_id):
    """Get the device to use for computation.
    
    Args:
        gpu_id: GPU device ID (-1 for CPU)
    
    Returns:
        Device string
    """
    if gpu_id >= 0 and torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
        print(f"Using GPU: {device}")
    else:
        device = "cpu"
        print("Using CPU")
    
    return device


def count_parameters(model):
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Total number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, predictor, optimizer, epoch, val_mrr, 
                   checkpoint_path, **kwargs):
    """Save model checkpoint.
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        optimizer: Optimizer
        epoch: Current epoch
        val_mrr: Validation MRR
        checkpoint_path: Path to save checkpoint
        **kwargs: Additional information to save
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'predictor_state_dict': predictor.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'val_mrr': val_mrr,
        **kwargs
    }
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(model, predictor, optimizer, checkpoint_path, device):
    """Load model checkpoint.
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        optimizer: Optimizer
        checkpoint_path: Path to checkpoint file
        device: Device to load to
    
    Returns:
        Dictionary containing checkpoint information
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    predictor.load_state_dict(checkpoint['predictor_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}, Validation MRR: {checkpoint['val_mrr']:.4f}")
    
    return checkpoint


def set_seed(seed=42):
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to {seed}")


def format_time(seconds):
    """Format time in seconds to human readable format.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{int(minutes)}m {seconds:.1f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"
