#!/usr/bin/env python3
"""
Demonstration script for top-K relation prediction with confidence thresholds.
"""

import sys
import os
import torch
import numpy as np

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_args
from utils import get_device, set_seed
from dataloader import UMLSDataLoader
from model import create_rgcn_model, create_relation_predictor


def demo_top_k_prediction():
    """Demonstrate top-K relation prediction functionality."""
    
    # Parse arguments
    args = get_args()
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Device setup
    device = get_device(args.gpu)
    
    print("="*60)
    print("TOP-K RELATION PREDICTION DEMONSTRATION")
    print("="*60)
    
    # Load data
    print("Loading UMLS dataset...")
    dataloader = UMLSDataLoader(args.data_path)
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = dataloader.get_data()
    
    # Get the reverse mapping for relation names
    id2rel = {v: k for k, v in rel2id.items()}
    
    # Debug: show some relation mappings
    print(f"Sample relation mappings:")
    for i in range(min(5, len(id2rel))):
        print(f"  {i} -> {id2rel.get(i, 'NOT_FOUND')}")
    print(f"Total relations: {len(id2rel)}")
    
    g = g.to(device)
    
    # Create model (untrained for demo)
    print("Creating RGCN model and relation predictor...")
    model = create_rgcn_model(
        g=g, h_dim=args.h_dim, out_dim=args.h_dim, num_bases=args.n_bases,
        num_layers=args.n_layers, dropout=args.dropout,
        use_self_loop=args.use_self_loop, layer_norm=args.layer_norm
    ).to(device)
    
    relation_predictor = create_relation_predictor(
        num_rels=num_rels, emb_dim=args.h_dim, 
        hidden_dim=args.relation_hidden_dim
    ).to(device)
    
    print(f"Model created with {num_entities} entities and {num_rels} relations")
    
    # Get some sample triples for demonstration
    sample_triples = test_triples[:10]  # First 10 test triples
    
    print(f"\nDemonstrating top-K relation prediction on {len(sample_triples)} sample triples...")
    print("="*60)
    
    # Get entity embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    # Test different K values and confidence thresholds
    for k in [3, 5, 10]:
        for threshold in [0.1, 0.3, 0.5]:
            print(f"\n--- Top-{k} Relations with Confidence Threshold {threshold} ---")
            print("True Relation | Top-K Predictions | Filtered Predictions | Confidence Scores")
            print("-" * 100)
            
            for i, (h, r, t) in enumerate(sample_triples):
                # Get entity embeddings
                h_emb = torch.tensor(entity_emb[h], device=device)
                t_emb = torch.tensor(entity_emb[t], device=device)
                
                # Predict top-K relations
                top_k_rels, top_k_confs, filtered_rels, filtered_confs = \
                    relation_predictor.predict_top_k_relations(h_emb, t_emb, k, threshold)
                
                # Convert relation IDs to names
                true_rel_name = id2rel.get(r, f"rel_{r}")
                top_k_names = [id2rel.get(pred, f"rel_{pred}") for pred in top_k_rels]
                filtered_names = [id2rel.get(pred, f"rel_{pred}") for pred in filtered_rels]
                
                # Format output
                top_k_str = str(top_k_names)
                filtered_str = str(filtered_names)
                conf_str = f"[{', '.join([f'{c:.3f}' for c in top_k_confs])}]"
                
                print(f"{true_rel_name:15s} | {top_k_str:35s} | {filtered_str:20s} | {conf_str}")
                
                # Only show first 5 examples to avoid clutter
                if i >= 4:
                    print("... (showing first 5 examples)")
                    break
            
            print("-" * 100)
    
    # Show probability distribution for one example
    print(f"\n--- Detailed Probability Distribution Example ---")
    h, r, t = sample_triples[0]
    true_rel_name = id2rel.get(r, f"rel_{r}")
    print(f"Entity pair: {h} -> {t} (True relation: {true_rel_name})")
    
    h_emb = torch.tensor(entity_emb[h], device=device)
    t_emb = torch.tensor(entity_emb[t], device=device)
    
    # Get all relation probabilities
    rel_ids, probabilities = relation_predictor.get_relation_probabilities(h_emb, t_emb)
    
    # Show top 10 relations by probability
    top_indices = np.argsort(probabilities)[::-1][:10]
    
    print("Top 10 predicted relations:")
    print("Relation Name | Relation ID | Probability | Rank")
    print("-" * 50)
    
    for rank, idx in enumerate(top_indices):
        rel_id = rel_ids[idx]
        prob = probabilities[idx]
        # Convert tensor to integer for dictionary lookup
        rel_id_int = rel_id.item() if hasattr(rel_id, 'item') else int(rel_id)
        rel_name = id2rel.get(rel_id_int, f"rel_{rel_id_int}")
        marker = "✓" if rel_id_int == r else " "
        print(f"{rel_name:15s} | {rel_id_int:11d} | {prob:11.4f} | {rank+1:4d} {marker}")
    
    print("="*60)
    print("Demonstration completed!")
    print("="*60)


if __name__ == "__main__":
    demo_top_k_prediction()
