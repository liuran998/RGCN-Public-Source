#!/usr/bin/env python3
"""
Demo script for detecting uncertain predictions and "no relation" scenarios.
"""

import torch
import numpy as np
import sys
sys.path.append('.')

from dataloader import UMLSDataLoader
from model import create_rgcn_model, create_relation_predictor
from utils import set_seed, get_device
from config import get_args

def demo_uncertainty_detection():
    args = get_args()
    set_seed(42)  # Use default seed
    device = get_device(args.gpu)
    
    print("="*60)
    print("UNCERTAINTY DETECTION DEMONSTRATION")
    print("="*60)
    
    dataloader = UMLSDataLoader(args.data_path)
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = dataloader.get_data()
    id2rel = {v: k for k, v in rel2id.items()}
    g = g.to(device)
    
    model = create_rgcn_model(g=g, h_dim=args.h_dim, out_dim=args.h_dim, num_bases=args.n_bases, num_layers=args.n_layers, dropout=args.dropout, use_self_loop=args.use_self_loop, layer_norm=args.layer_norm).to(device)
    relation_predictor = create_relation_predictor(num_rels=num_rels, emb_dim=args.h_dim, hidden_dim=args.relation_hidden_dim).to(device)
    
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    test_scenarios = [
        ("Known relation", test_triples[0]),
        ("Random pair", (0, 0, 50)),
        ("Another random", (100, 0, 25))
    ]
    
    for scenario_name, (h, r, t) in test_scenarios:
        print(f"\n--- {scenario_name} ---")
        if h < len(entity_emb) and t < len(entity_emb):
            h_emb = torch.tensor(entity_emb[h], device=device)
            t_emb = torch.tensor(entity_emb[t], device=device)
            
            uncertainty = relation_predictor.get_prediction_uncertainty(h_emb, t_emb)
            print(f"Confidence: {uncertainty['confidence']:.4f}")
            print(f"Entropy: {uncertainty['entropy']:.4f}")
            print(f"Is uncertain: {uncertainty['is_uncertain']}")
            
            if uncertainty['is_uncertain']:
                print("UNCERTAIN - No confident relation detected")
            else:
                print("CONFIDENT - Relation predicted")
    
    print("\nDemonstration completed!")

if __name__ == "__main__":
    demo_uncertainty_detection()
