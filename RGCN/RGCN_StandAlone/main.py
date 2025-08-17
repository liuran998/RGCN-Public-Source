#!/usr/bin/env python3
"""
Main script for RGCN link prediction and relation learning on UMLS dataset.
"""

import os
import sys
import time

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_args
from utils import get_device, count_parameters, create_directories, set_seed
from dataloader import UMLSDataLoader
from model import create_rgcn_model, create_distmult_predictor, create_relation_predictor
from train import train_model, train_joint_model, train_relation_learning_only
from evaluate import evaluate_both_corruptions, print_comprehensive_results, evaluate_relation_prediction, print_relation_prediction_results, evaluate_top_k_relation_prediction, print_top_k_results_with_names, evaluate_relation_prediction_with_uncertainty, print_uncertainty_evaluation_results


def main():
    """Main function."""
    # Parse arguments
    args = get_args()
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Create necessary directories
    create_directories([args.checkpoint_dir, args.log_dir])
    
    # Device setup
    device = get_device(args.gpu)
    
    # Load data
    print("="*50)
    print("LOADING DATA")
    print("="*50)
    
    data_loader = UMLSDataLoader(args.data_path)
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = data_loader.get_data()
    
    # Get the reverse mapping for relation names
    id2rel = {v: k for k, v in rel2id.items()}
    
    # Get the reverse mapping for entity names
    id2entity = {v: k for k, v in entity2id.items()}
    
    # Move graph to device
    g = g.to(device)
    
    # Get all triples for filtering
    all_triples = data_loader.get_all_triples()
    
    # Create model
    print("\n" + "="*50)
    print("CREATING MODEL")
    print("="*50)
    
    print(f"Creating RGCN model: h_dim={args.h_dim}, n_bases={args.n_bases}, n_layers={args.n_layers}")
    model = create_rgcn_model(
        g=g, h_dim=args.h_dim, out_dim=args.h_dim, num_bases=args.n_bases,
        num_layers=args.n_layers, dropout=args.dropout, 
        use_self_loop=args.use_self_loop, layer_norm=args.layer_norm
    ).to(device)
    
    # Print model info
    model_params = count_parameters(model)
    print(f"Model parameters: {model_params:,}")
    
    # Task-specific setup
    if args.task == "link_prediction":
        print(f"\nTask: Link Prediction Only")
        
        # Create DistMult predictor
        link_predictor = create_distmult_predictor(num_rels=num_rels, emb_dim=args.h_dim).to(device)
        predictor_params = count_parameters(link_predictor)
        print(f"Link predictor parameters: {predictor_params:,}")
        print(f"Total parameters: {model_params + predictor_params:,}")
        
        # Training
        print("\n" + "="*50)
        print("STARTING LINK PREDICTION TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        test_mrr, test_hits = train_model(
            model, link_predictor, g, train_triples, valid_triples, test_triples,
            all_triples, entity2id, rel2id, device, args
        )
        
        training_time = time.time() - start_time
        
        # Comprehensive evaluation
        print("\n" + "="*50)
        print("COMPREHENSIVE EVALUATION")
        print("="*50)
        
        # Load best checkpoint for evaluation
        checkpoint_path = f'{args.checkpoint_dir}/best_dgl_rgcn_umls.pt'
        if os.path.exists(checkpoint_path):
            import torch
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            link_predictor.load_state_dict(checkpoint['predictor_state_dict'])
            print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")
        
        # Evaluate with both head and tail corruption
        tail_mrr, tail_hits, head_mrr, head_hits = evaluate_both_corruptions(
            model, link_predictor, g, test_triples, all_triples,
            entity2id, rel2id, device, args.hits_k
        )
        
        # Print comprehensive results
        print_comprehensive_results(tail_mrr, tail_hits, head_mrr, head_hits)
        
        # Final summary
        print("\n" + "="*50)
        print("FINAL SUMMARY")
        print("="*50)
        print(f"Training completed in {time.strftime('%H:%M:%S', time.gmtime(training_time))}")
        print(f"Best validation MRR: {checkpoint['val_mrr']:.4f}")
        print(f"Test MRR (tail corruption): {tail_mrr:.4f}")
        print(f"Test MRR (head corruption): {head_mrr:.4f}")
        print(f"Average test MRR: {(tail_mrr + head_mrr) / 2:.4f}")
        if 'checkpoint_path' in locals():
            print(f"Model saved to: {checkpoint_path}")
        print("="*50)
        
    elif args.task == "relation_learning":
        print(f"\nTask: Relation Learning Only")
        
        # Create relation predictor
        relation_predictor = create_relation_predictor(
            num_rels=num_rels, emb_dim=args.h_dim, 
            hidden_dim=args.relation_hidden_dim
        ).to(device)
        
        predictor_params = count_parameters(relation_predictor)
        print(f"Relation predictor parameters: {predictor_params:,}")
        print(f"Total parameters: {model_params + predictor_params:,}")
        
        # Training
        print("\n" + "="*50)
        print("STARTING RELATION LEARNING TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        test_results = train_relation_learning_only(
            model, relation_predictor, g, train_triples, valid_triples, test_triples,
            all_triples, entity2id, rel2id, device, args
        )
        
        training_time = time.time() - start_time
        
        # Final summary
        print("\n" + "="*50)
        print("FINAL SUMMARY")
        print("="*50)
        print(f"Training completed in {time.strftime('%H:%M:%S', time.gmtime(training_time))}")
        print(f"Test accuracy: {test_results['accuracy']:.4f}")
        print(f"Test precision: {test_results['precision']:.4f}")
        print(f"Test recall: {test_results['recall']:.4f}")
        print(f"Test F1: {test_results['f1_score']:.4f}")
        print("="*50)
        
    elif args.task == "joint":
        print(f"\nTask: Joint Training (Link Prediction + Relation Learning)")
        
        # Create both predictors
        link_predictor = create_distmult_predictor(num_rels=num_rels, emb_dim=args.h_dim).to(device)
        relation_predictor = create_relation_predictor(
            num_rels=num_rels, emb_dim=args.h_dim, 
            hidden_dim=args.relation_hidden_dim
        ).to(device)
        
        link_params = count_parameters(link_predictor)
        relation_params = count_parameters(relation_predictor)
        total_params = model_params + link_params + relation_params
        
        print(f"Link predictor parameters: {link_params:,}")
        print(f"Relation predictor parameters: {relation_params:,}")
        print(f"Total parameters: {total_params:,}")
        
        # Joint training
        print("\n" + "="*50)
        print("STARTING JOINT TRAINING")
        print("="*50)
        
        start_time = time.time()
        
        test_link_mrr, test_relation_accuracy = train_joint_model(
            model, link_predictor, relation_predictor, g, train_triples, valid_triples, test_triples,
            all_triples, entity2id, rel2id, device, args
        )
        
        training_time = time.time() - start_time
        
        # Comprehensive evaluation for both tasks
        print("\n" + "="*50)
        print("COMPREHENSIVE EVALUATION")
        print("="*50)
        
        # Link prediction evaluation
        print("\n--- LINK PREDICTION EVALUATION ---")
        tail_mrr, tail_hits, head_mrr, head_hits = evaluate_both_corruptions(
            model, link_predictor, g, test_triples, all_triples,
            entity2id, rel2id, device, args.hits_k
        )
        print_comprehensive_results(tail_mrr, tail_hits, head_mrr, head_hits)
        
        # Relation prediction evaluation with uncertainty detection
        print("\n--- RELATION PREDICTION EVALUATION ---")
        relation_results = evaluate_relation_prediction(
            model, relation_predictor, g, test_triples,
            entity2id, rel2id, device, num_samples=100
        )
        print_relation_prediction_results(relation_results)
        
        # Uncertainty detection evaluation
        if args.enable_uncertainty_detection:
            print("\n--- UNCERTAINTY DETECTION EVALUATION ---")
            uncertainty_results = evaluate_relation_prediction_with_uncertainty(
                model, relation_predictor, g, test_triples,
                entity2id, rel2id, device, num_samples=100,
                confidence_threshold=args.uncertainty_confidence_threshold,
                entropy_threshold=args.uncertainty_entropy_threshold
            )
            print_uncertainty_evaluation_results(uncertainty_results, id2rel)
        
        # Export comprehensive predictions to CSV
        if args.export_csv:
            print("\n--- EXPORTING PREDICTIONS TO CSV ---")
            from evaluate import export_comprehensive_predictions_to_csv
            csv_file = export_comprehensive_predictions_to_csv(
                model, relation_predictor, g, test_triples,
                entity2id, rel2id, device, args.data_path,
                output_dir="predictions_csv",
                top_k_values=[3]  # Only top-3 for CSV export
            )
            print(f"All predictions exported to: {csv_file}")
        else:
            print("\n--- CSV EXPORT DISABLED ---")
            print("Use --export-csv to enable CSV export of all predictions")
        
        # Evaluate top-K relation prediction
        print("\n" + "="*50)
        print("TOP-K RELATION PREDICTION EVALUATION")
        print("="*50)
        
        # Test different K values and confidence thresholds
        for k in args.top_k_values:
            for threshold in args.confidence_thresholds:
                top_k_results = evaluate_top_k_relation_prediction(
                    model, relation_predictor, g, test_triples,
                    entity2id, rel2id, device, k=k, confidence_threshold=threshold
                )
                print_top_k_results_with_names(top_k_results, id2rel)
                print("-" * 50)
        
        # Print comprehensive results
        print_comprehensive_results(tail_mrr, tail_hits, head_mrr, head_hits)
        print_relation_prediction_results(relation_results)
        
        # Final summary
        print("\n" + "="*50)
        print("FINAL SUMMARY")
        print("="*50)
        print(f"Training completed in {time.strftime('%H:%M:%S', time.gmtime(training_time))}")
        if 'checkpoint' in locals():
            print(f"Best combined score: {checkpoint['val_mrr']:.4f}")
        print(f"Test MRR (tail corruption): {tail_mrr:.4f}")
        print(f"Test MRR (head corruption): {head_mrr:.4f}")
        print(f"Average test MRR: {(tail_mrr + head_mrr) / 2:.4f}")
        print(f"Test relation accuracy: {relation_results['accuracy']:.4f}")
        if 'checkpoint_path' in locals():
            print(f"Model saved to: {checkpoint_path}")
        print("="*50)
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
