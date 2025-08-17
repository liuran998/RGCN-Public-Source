#!/usr/bin/env python3
"""
Test script to verify that all modules can be imported correctly.
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test importing all modules."""
    print("Testing module imports...")
    
    try:
        from config import get_args, DEFAULT_CONFIG
        print("✓ config.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import config.py: {e}")
        return False
    
    try:
        from utils import negative_sampling, get_device, count_parameters
        print("✓ utils.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import utils.py: {e}")
        return False
    
    try:
        from dataloader import UMLSDataLoader
        print("✓ dataloader.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import dataloader.py: {e}")
        return False
    
    try:
        from model import RGCNModel, DistMultPredictor, create_rgcn_model
        print("✓ model.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import model.py: {e}")
        return False
    
    try:
        from evaluate import evaluate_filtered, print_evaluation_results
        print("✓ evaluate.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import evaluate.py: {e}")
        return False
    
    try:
        from train import LinkPredictionTrainer, JointTrainer, train_model, train_joint_model
        print("✓ train.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import train.py: {e}")
        return False
    
    try:
        from main import main
        print("✓ main.py imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import main.py: {e}")
        return False
    
    print("\nAll modules imported successfully! ✓")
    return True

def test_config():
    """Test configuration functionality."""
    print("\nTesting configuration...")
    
    try:
        from config import DEFAULT_CONFIG
        print(f"✓ Default config loaded with {len(DEFAULT_CONFIG)} parameters")
        
        # Test some key parameters
        assert 'h_dim' in DEFAULT_CONFIG
        assert 'n_epochs' in DEFAULT_CONFIG
        assert 'lr' in DEFAULT_CONFIG
        assert 'task' in DEFAULT_CONFIG
        assert 'relation_loss_weight' in DEFAULT_CONFIG
        print("✓ Key configuration parameters verified")
        
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False
    
    return True

def test_model_creation():
    """Test model creation (without actual training)."""
    print("\nTesting model creation...")
    
    try:
        import torch
        import dgl
        
        # Create a simple test graph
        g = dgl.heterograph({
            ('entity', 'rel', 'entity'): ([0, 1], [1, 2])
        })
        g.edata['etype'] = torch.tensor([0, 0], dtype=torch.long)
        
        from model import create_rgcn_model, create_distmult_predictor, create_relation_predictor
        
        # Create model
        model = create_rgcn_model(
            g=g, h_dim=10, out_dim=10, num_bases=2, 
            num_layers=2, dropout=0.0
        )
        print("✓ RGCN model created successfully")
        
        # Create link predictor
        link_predictor = create_distmult_predictor(num_rels=1, emb_dim=10)
        print("✓ DistMult predictor created successfully")
        
        # Create relation predictor
        relation_predictor = create_relation_predictor(num_rels=1, emb_dim=10)
        print("✓ Relation predictor created successfully")
        
        # Test forward pass
        with torch.no_grad():
            embeddings = model()
            assert embeddings.shape == (g.number_of_nodes('entity'), 10)
        print("✓ Model forward pass successful")
        
    except Exception as e:
        print(f"✗ Model creation test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    print("="*50)
    print("RGCN MODULAR STRUCTURE TEST")
    print("="*50)
    
    success = True
    
    # Test imports
    success &= test_imports()
    
    # Test configuration
    success &= test_config()
    
    # Test model creation
    success &= test_model_creation()
    
    print("\n" + "="*50)
    if success:
        print("ALL TESTS PASSED! ✓")
        print("The modular structure is working correctly.")
    else:
        print("SOME TESTS FAILED! ✗")
        print("Please check the error messages above.")
    print("="*50)
