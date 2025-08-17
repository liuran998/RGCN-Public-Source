#!/usr/bin/env python3
"""
Comprehensive demo script showcasing all RGCN features:
- Link prediction
- Relation learning  
- Top-K relation prediction
- Uncertainty detection
- Confidence thresholds
"""

import torch
import numpy as np
import sys
sys.path.append('.')

from dataloader import UMLSDataLoader
from model import create_rgcn_model, create_distmult_predictor, create_relation_predictor
from utils import set_seed, get_device
from config import get_args


def demo_comprehensive_features():
    """Demonstrate all RGCN features comprehensively."""
    
    args = get_args()
    set_seed(42)
    device = get_device(args.gpu)
    
    print("="*80)
    print("COMPREHENSIVE RGCN DEMONSTRATION")
    print("="*80)
    print("Features:")
    print("✓ Link Prediction")
    print("✓ Relation Learning") 
    print("✓ Top-K Relation Prediction")
    print("✓ Uncertainty Detection")
    print("✓ Confidence Thresholds")
    print("✓ Entropy Analysis")
    print("="*80)
    
    # Load data
    print("Loading UMLS dataset...")
    dataloader = UMLSDataLoader(args.data_path)
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = dataloader.get_data()
    id2rel = {v: k for k, v in rel2id.items()}
    g = g.to(device)
    
    # Create models
    print("Creating RGCN models...")
    model = create_rgcn_model(
        g=g, h_dim=args.h_dim, out_dim=args.h_dim, num_bases=args.n_bases,
        num_layers=args.n_layers, dropout=args.dropout,
        use_self_loop=args.use_self_loop, layer_norm=args.layer_norm
    ).to(device)
    
    link_predictor = create_distmult_predictor(num_rels=num_rels, emb_dim=args.h_dim).to(device)
    relation_predictor = create_relation_predictor(num_rels=num_rels, emb_dim=args.h_dim, hidden_dim=args.relation_hidden_dim).to(device)
    
    print(f"Models created: {num_entities} entities, {num_rels} relations")
    
    # Get entity embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    # Sample test cases
    sample_triples = test_triples[:5]
    
    print(f"\n{'='*80}")
    print("1. TOP-K RELATION PREDICTION DEMONSTRATION")
    print(f"{'='*80}")
    
    for k in [3, 5]:
        for threshold in [0.1, 0.5]:
            print(f"\n--- Top-{k} Relations (Confidence Threshold: {threshold}) ---")
            print("True Relation | Top-K Predictions | Filtered Predictions | Confidence")
            print("-" * 90)
            
            for h, r, t in sample_triples:
                h_emb = torch.tensor(entity_emb[h], device=device)
                t_emb = torch.tensor(entity_emb[t], device=device)
                
                top_k_rels, top_k_confs, filtered_rels, filtered_confs = \
                    relation_predictor.predict_top_k_relations(h_emb, t_emb, k, threshold)
                
                true_rel_name = id2rel.get(r, f"rel_{r}")
                top_k_names = [id2rel.get(pred, f"rel_{pred}") for pred in top_k_rels]
                filtered_names = [id2rel.get(pred, f"rel_{pred}") for pred in filtered_rels]
                
                top_k_str = str(top_k_names)
                filtered_str = str(filtered_names)
                conf_str = f"[{', '.join([f'{c:.3f}' for c in top_k_confs])}]"
                
                print(f"{true_rel_name:15s} | {top_k_str:35s} | {filtered_str:20s} | {conf_str}")
    
    print(f"\n{'='*80}")
    print("2. UNCERTAINTY DETECTION DEMONSTRATION")
    print(f"{'='*80}")
    
    # Test different scenarios
    test_scenarios = [
        ("Known relation", test_triples[0]),
        ("Random pair", (0, 0, 50)),
        ("Edge case", (num_entities-1, 0, 1))
    ]
    
    for scenario_name, (h, r, t) in test_scenarios:
        print(f"\n--- {scenario_name} ---")
        print(f"Entity pair: {h} -> {t}")
        
        if h < len(entity_emb) and t < len(entity_emb):
            h_emb = torch.tensor(entity_emb[h], device=device)
            t_emb = torch.tensor(entity_emb[t], device=device)
            
            # Get uncertainty metrics
            uncertainty = relation_predictor.get_prediction_uncertainty(h_emb, t_emb)
            
            print(f"Confidence: {uncertainty['confidence']:.4f}")
            print(f"Entropy: {uncertainty['entropy']:.4f}")
            print(f"Margin (top1 - top2): {uncertainty['margin']:.4f}")
            print(f"Is uncertain: {uncertainty['is_uncertain']}")
            
            # Test uncertainty-based prediction
            predicted_rels, confidences, is_uncertain, entropy = \
                relation_predictor.predict_relations_with_uncertainty(h_emb, t_emb, 
                                                                   confidence_threshold=0.8, 
                                                                   entropy_threshold=0.5)
            
            if is_uncertain:
                print(f"UNCERTAIN PREDICTION - No confident relation detected")
                print(f"  This could indicate: no relation exists, or model is unsure")
            else:
                print(f"CONFIDENT PREDICTION - Relation: {id2rel.get(predicted_rels[0], f'rel_{predicted_rels[0]}')}")
                print(f"  Confidence: {confidences[0]:.4f}")
            
            if scenario_name.startswith("Known relation"):
                true_rel_name = id2rel.get(r, f"rel_{r}")
                print(f"True relation: {true_rel_name}")
    
    print(f"\n{'='*80}")
    print("3. PROBABILITY DISTRIBUTION ANALYSIS")
    print(f"{'='*80}")
    
    # Show detailed probability distribution for one example
    h, r, t = sample_triples[0]
    true_rel_name = id2rel.get(r, f"rel_{r}")
    print(f"Entity pair: {h} -> {t} (True relation: {true_rel_name})")
    
    h_emb = torch.tensor(entity_emb[h], device=device)
    t_emb = torch.tensor(entity_emb[t], device=device)
    
    # Get all relation probabilities
    rel_ids, probabilities = relation_predictor.get_relation_probabilities(h_emb, t_emb)
    
    # Show top 15 relations by probability
    top_indices = np.argsort(probabilities)[::-1][:15]
    
    print("\nTop 15 predicted relations:")
    print("Relation Name | Relation ID | Probability | Rank | Confidence Level")
    print("-" * 70)
    
    for rank, idx in enumerate(top_indices):
        rel_id = rel_ids[idx]
        prob = probabilities[idx]
        rel_name = id2rel.get(rel_id, f"rel_{rel_id}")
        
        # Determine confidence level
        if prob > 0.8:
            confidence_level = "HIGH"
        elif prob > 0.5:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"
        
        marker = "✓" if rel_id == r else " "
        print(f"{rel_name:15s} | {rel_id:11d} | {prob:11.4f} | {rank+1:4d} | {confidence_level:8s} {marker}")
    
    print(f"\n{'='*80}")
    print("4. UNCERTAINTY THRESHOLD ANALYSIS")
    print(f"{'='*80}")
    
    # Test different confidence and entropy thresholds
    confidence_thresholds = [0.6, 0.7, 0.8, 0.9]
    entropy_thresholds = [0.3, 0.5, 0.7, 1.0]
    
    print("Testing different threshold combinations:")
    print("Confidence | Entropy | Uncertain | Confident | Total")
    print("-" * 55)
    
    for conf_thresh in confidence_thresholds:
        for ent_thresh in entropy_thresholds:
            uncertain_count = 0
            confident_count = 0
            
            for h, r, t in sample_triples:
                if h < len(entity_emb) and t < len(entity_emb):
                    h_emb = torch.tensor(entity_emb[h], device=device)
                    t_emb = torch.tensor(entity_emb[t], device=device)
                    
                    predicted_rels, confidences, is_uncertain, entropy = \
                        relation_predictor.predict_relations_with_uncertainty(h_emb, t_emb, 
                                                                           conf_thresh, ent_thresh)
                    
                    if is_uncertain:
                        uncertain_count += 1
                    else:
                        confident_count += 1
            
            total = uncertain_count + confident_count
            print(f"{conf_thresh:10.1f} | {ent_thresh:7.1f} | {uncertain_count:9d} | {confident_count:9d} | {total:5d}")
    
    print(f"\n{'='*80}")
    print("5. SUMMARY AND INSIGHTS")
    print(f"{'='*80}")
    
    print("Key Features Demonstrated:")
    print("✓ Top-K relation prediction with configurable K values")
    print("✓ Confidence-based filtering of predictions")
    print("✓ Entropy-based uncertainty detection")
    print("✓ Confidence threshold analysis")
    print("✓ Probability distribution visualization")
    print("✓ 'No relation' scenario detection")
    
    print("\nPractical Applications:")
    print("• Knowledge Graph Completion: Only add high-confidence predictions")
    print("• Quality Control: Flag uncertain cases for human review")
    print("• Active Learning: Focus on uncertain regions")
    print("• Confidence Scoring: Provide reliability metrics for predictions")
    
    print(f"\n{'='*80}")
    print("DEMONSTRATION COMPLETED!")
    print(f"{'='*80}")


if __name__ == "__main__":
    demo_comprehensive_features()
