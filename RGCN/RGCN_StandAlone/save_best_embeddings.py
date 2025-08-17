#!/usr/bin/env python3
"""
Extract and save the best entity and relation embeddings from standalone RGCN training
"""

import torch
import numpy as np
import pickle
import os
import sys

# Add the current directory to path to import the RGCN model
sys.path.append('.')

from dgl_rgcn_umls import load_umls_data, RGCNModel, DistMultPredictor

def save_best_embeddings():
    """Extract and save the best embeddings from the standalone RGCN training."""
    
    print("🔍 Loading best standalone RGCN checkpoint...")
    
    # Load data to get entity and relation mappings
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = load_umls_data("../data/Data/UMLS")
    
    # Create model and predictor
    model = RGCNModel(
        g=g, h_dim=100, out_dim=100, num_bases=4,
        num_layers=2, dropout=0.0, use_self_loop=False, layer_norm=False
    )
    
    predictor = DistMultPredictor(num_rels=num_rels, emb_dim=100)
    
    # Load the best checkpoint
    checkpoint_path = 'best_dgl_rgcn_umls.pt'
    if os.path.exists(checkpoint_path):
        print(f"📥 Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        predictor.load_state_dict(checkpoint['predictor_state_dict'])
        print("✅ Checkpoint loaded successfully!")
    else:
        print(f"❌ Checkpoint not found at {checkpoint_path}")
        return
    
    print("🔍 Extracting embeddings...")
    model.eval()
    predictor.eval()
    
    with torch.no_grad():
        # Get trained entity embeddings by running the model forward pass
        g = g.to('cpu')  # Ensure graph is on CPU
        entity_emb = model(None).cpu().numpy()  # Pass None for full graph forward pass
        
        # Get relation embeddings from predictor
        rel_emb = predictor.rel_emb.weight.cpu().numpy()
    
    print(f"✅ Extracted embeddings: Entity {entity_emb.shape}, Relation {rel_emb.shape}")
    
    # Save to data/RGCN_Pretrained folder
    output_dir = "../data/RGCN_Pretrained"
    os.makedirs(output_dir, exist_ok=True)
    
    print("💾 Saving embeddings...")
    
    # Save as .npy files
    np.save(os.path.join(output_dir, 'dgl_rgcn_umls_entity_embeddings.npy'), entity_emb)
    np.save(os.path.join(output_dir, 'dgl_rgcn_umls_relation_embeddings.npy'), rel_emb)
    
    # Save as .pkl file with metadata
    embeddings_dict = {
        'entity_embeddings': entity_emb,
        'relation_embeddings': rel_emb,
        'entity2id': entity2id,
        'rel2id': rel2id,
        'model_config': {
            'h_dim': 100, 
            'n_bases': 4, 
            'n_layers': 2, 
            'dropout': 0.0, 
            'use_self_loop': False, 
            'layer_norm': False
        },
        'dataset_info': {
            'num_entities': num_entities, 
            'num_relations': num_rels, 
            'train_triples': len(train_triples), 
            'valid_triples': len(valid_triples), 
            'test_triples': len(test_triples)
        },
        'training_info': {
            'best_validation_mrr': 0.8553,
            'best_epoch': 349,
            'total_epochs': 500,
            'final_test_mrr': 0.8361
        }
    }
    
    with open(os.path.join(output_dir, 'dgl_rgcn_umls_embeddings.pkl'), 'wb') as f:
        pickle.dump(embeddings_dict, f)
    
    print("✅ Embeddings saved successfully!")
    print(f"📁 Files saved to: {output_dir}")
    print(f"   - dgl_rgcn_umls_entity_embeddings.npy ({entity_emb.shape})")
    print(f"   - dgl_rgcn_umls_relation_embeddings.npy ({rel_emb.shape})")
    print(f"   - dgl_rgcn_umls_embeddings.pkl (with metadata)")

if __name__ == "__main__":
    save_best_embeddings()
