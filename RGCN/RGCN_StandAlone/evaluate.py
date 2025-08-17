#!/usr/bin/env python3
"""
Evaluation functions for RGCN link prediction and relation learning.
"""

import numpy as np
import torch
from tqdm import tqdm
from utils import format_time
import time
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import csv
import os


def evaluate_filtered(model, predictor, g, test_triples, all_triples, 
                     entity2id, rel2id, device, hits_k=(1, 3, 10)):
    """Evaluate with filtered setting (remove known positive triples).
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        g: DGL graph
        test_triples: Test triples
        all_triples: All known triples for filtering
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to compute on
        hits_k: List of K values for Hits@K
        
    Returns:
        Tuple of (MRR, Hits@K dictionary)
    """
    model.eval()
    predictor.eval()
    
    print("Starting filtered evaluation...")
    start_time = time.time()
    
    # Create set of all known triples for filtering
    all_triple_set = set()
    for h, r, t in all_triples:
        all_triple_set.add((h, r, t))
    
    # Get embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
        rel_emb = predictor.rel_emb.weight.cpu().numpy()
    
    mrr_list = []
    hits_at_k = {k: 0 for k in hits_k}
    
    for h, r, t in tqdm(test_triples, desc="Evaluating"):
        # Get embeddings
        h_emb = entity_emb[h]
        r_emb = rel_emb[r]
        t_emb = entity_emb[t]
        
        # Score for positive triple
        pos_score = np.sum(h_emb * r_emb * t_emb)
        
        # Generate negative scores by corrupting tail
        neg_scores = []
        for neg_t in range(len(entity_emb)):
            if neg_t == t:
                continue
            
            # Filter: skip if (h, r, neg_t) is a known positive triple
            if (h, r, neg_t) in all_triple_set:
                continue
            
            neg_t_emb = entity_emb[neg_t]
            neg_score = np.sum(h_emb * r_emb * neg_t_emb)
            neg_scores.append(neg_score)
        
        # Calculate ranking
        all_scores = [pos_score] + neg_scores
        rank = 1
        for score in all_scores[1:]:
            if score > pos_score:
                rank += 1
        
        # Calculate MRR and Hits@K
        mrr_list.append(1.0 / rank)
        for k in hits_k:
            if rank <= k:
                hits_at_k[k] += 1
    
    # Calculate final metrics
    mrr = np.mean(mrr_list)
    hits_at_k = {k: v / len(test_triples) for k, v in hits_at_k.items()}
    
    eval_time = time.time() - start_time
    print(f"Evaluation completed in {format_time(eval_time)}")
    
    return mrr, hits_at_k


def evaluate_top_k_relation_prediction(model, relation_predictor, g, test_triples, 
                                     entity2id, rel2id, device, k=5, confidence_threshold=0.1):
    """Evaluate top-K relation prediction performance.
    
    Args:
        model: RGCN model
        relation_predictor: Relation predictor
        g: DGL graph
        test_triples: Test triples
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to compute on
        k: Number of top relations to predict
        confidence_threshold: Minimum confidence threshold
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    relation_predictor.eval()
    
    print(f"Starting top-{k} relation prediction evaluation...")
    print(f"Confidence threshold: {confidence_threshold}")
    start_time = time.time()
    
    # Get embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    true_relations = []
    top_k_predictions = []
    filtered_predictions = []
    confidence_scores = []
    
    for h, r, t in tqdm(test_triples, desc=f"Evaluating top-{k} relation prediction"):
        # Get entity embeddings
        h_emb = torch.tensor(entity_emb[h], device=device)
        t_emb = torch.tensor(entity_emb[t], device=device)
        
        # Predict top-K relations
        top_k_rels, top_k_confs, filtered_rels, filtered_confs = \
            relation_predictor.predict_top_k_relations(h_emb, t_emb, k, confidence_threshold)
        
        # Store results
        true_relations.append(r)
        top_k_predictions.append(top_k_rels)
        filtered_predictions.append(filtered_rels)
        confidence_scores.append(top_k_confs)
    
    # Calculate metrics
    metrics = calculate_top_k_metrics(true_relations, top_k_predictions, filtered_predictions, k)
    
    eval_time = time.time() - start_time
    print(f"Top-{k} relation prediction evaluation completed in {format_time(eval_time)}")
    
    return {
        'k': k,
        'confidence_threshold': confidence_threshold,
        'metrics': metrics,
        'true_relations': true_relations,
        'top_k_predictions': top_k_predictions,
        'filtered_predictions': filtered_predictions,
        'confidence_scores': confidence_scores
    }


def calculate_top_k_metrics(true_relations, top_k_predictions, filtered_predictions, k):
    """Calculate metrics for top-K relation prediction.
    
    Args:
        true_relations: List of true relation IDs
        top_k_predictions: List of top-K predicted relation IDs
        filtered_predictions: List of filtered predictions (above threshold)
        k: Number of top relations
        
    Returns:
        Dictionary of metrics
    """
    # Top-K accuracy (true relation in top-K predictions)
    top_k_correct = 0
    filtered_correct = 0
    total_samples = len(true_relations)
    
    # Precision and recall for filtered predictions
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for i, true_rel in enumerate(true_relations):
        top_k_preds = top_k_predictions[i]
        filtered_preds = filtered_predictions[i]
        
        # Check if true relation is in top-K
        if true_rel in top_k_preds:
            top_k_correct += 1
        
        # Check if true relation is in filtered predictions
        if true_rel in filtered_preds:
            filtered_correct += 1
            true_positives += 1
        else:
            false_negatives += 1
        
        # Count false positives in filtered predictions
        false_positives += len(filtered_preds)
    
    # Calculate metrics
    top_k_accuracy = top_k_correct / total_samples
    filtered_accuracy = filtered_correct / total_samples
    
    # Precision and recall
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Average number of predictions per sample
    avg_predictions = np.mean([len(preds) for preds in filtered_predictions])
    
    return {
        'top_k_accuracy': top_k_accuracy,
        'filtered_accuracy': filtered_accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'avg_predictions_per_sample': avg_predictions,
        'total_samples': total_samples,
        'top_k_correct': top_k_correct,
        'filtered_correct': filtered_correct
    }


def print_top_k_results(results):
    """Print top-K relation prediction results.
    
    Args:
        results: Dictionary of evaluation results
    """
    metrics = results['metrics']
    
    print(f"\n=== Top-{results['k']} Relation Prediction Results ===")
    print(f"Confidence Threshold: {results['confidence_threshold']}")
    print(f"Top-{results['k']} Accuracy: {metrics['top_k_accuracy']:.4f}")
    print(f"Filtered Accuracy: {metrics['filtered_accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Average Predictions per Sample: {metrics['avg_predictions_per_sample']:.2f}")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"Top-{results['k']} Correct: {metrics['top_k_correct']}")
    print(f"Filtered Correct: {metrics['filtered_correct']}")
    
    # Show some example predictions with relation names
    print(f"\nExample Predictions (first 5 samples):")
    print("True | Top-K Predictions | Filtered Predictions")
    print("-" * 80)
    
    for i in range(min(5, len(results['true_relations']))):
        true_rel = results['true_relations'][i]
        top_k_preds = results['top_k_predictions'][i]
        filtered_preds = results['filtered_predictions'][i]
        
        # Convert IDs to names for display
        true_rel_name = f"rel_{true_rel}"  # Default fallback
        top_k_names = [f"rel_{pred}" for pred in top_k_preds]
        filtered_names = [f"rel_{pred}" for pred in filtered_preds]
        
        print(f"{true_rel_name:12s} | {str(top_k_names):35s} | {str(filtered_names)}")
    
    print("-" * 80)


def print_top_k_results_with_names(results, rel2id):
    """Print top-K relation prediction results with actual relation names.
    
    Args:
        results: Dictionary of evaluation results
        rel2id: Dictionary mapping relation IDs to names
    """
    metrics = results['metrics']
    
    print(f"\n=== Top-{results['k']} Relation Prediction Results ===")
    print(f"Confidence Threshold: {results['confidence_threshold']}")
    print(f"Top-{results['k']} Accuracy: {metrics['top_k_accuracy']:.4f}")
    print(f"Filtered Accuracy: {metrics['filtered_accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"Average Predictions per Sample: {metrics['avg_predictions_per_sample']:.2f}")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"Top-{results['k']} Correct: {metrics['top_k_correct']}")
    print(f"Filtered Correct: {metrics['filtered_correct']}")
    
    # Show some example predictions with relation names
    print(f"\nExample Predictions (first 5 samples):")
    print("True Relation | Top-K Predictions | Filtered Predictions")
    print("-" * 100)
    
    for i in range(min(5, len(results['true_relations']))):
        true_rel = results['true_relations'][i]
        top_k_preds = results['top_k_predictions'][i]
        filtered_preds = results['filtered_predictions'][i]
        
        # Convert IDs to names for display
        true_rel_name = rel2id.get(true_rel, f"rel_{true_rel}")
        top_k_names = [rel2id.get(pred, f"rel_{pred}") for pred in top_k_preds]
        filtered_names = [rel2id.get(pred, f"rel_{pred}") for pred in filtered_preds]
        
        print(f"{true_rel_name:15s} | {str(top_k_names):35s} | {str(filtered_names)}")
    
    print("-" * 100)


def evaluate_relation_prediction(model, relation_predictor, g, test_triples, 
                               entity2id, rel2id, device, num_samples=None):
    """Evaluate relation prediction performance.
    
    Args:
        model: RGCN model
        relation_predictor: Relation predictor
        g: DGL graph
        test_triples: Test triples
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to compute on
        num_samples: Number of samples to evaluate (None for all)
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    relation_predictor.eval()
    
    print("Starting relation prediction evaluation...")
    start_time = time.time()
    
    # Sample test triples if specified
    if num_samples and num_samples < len(test_triples):
        indices = np.random.choice(len(test_triples), num_samples, replace=False)
        eval_triples = test_triples[indices]
    else:
        eval_triples = test_triples
    
    # Get embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    true_relations = []
    predicted_relations = []
    confidence_scores = []
    
    for h, r, t in tqdm(eval_triples, desc="Evaluating relation prediction"):
        # Get entity embeddings
        h_emb = torch.tensor(entity_emb[h], device=device)
        t_emb = torch.tensor(entity_emb[t], device=device)
        
        # Predict relation
        pred_rel, confidence = relation_predictor.predict_relation(h_emb, t_emb)
        
        # Store results
        true_relations.append(r)
        predicted_relations.append(pred_rel)
        confidence_scores.append(confidence)
    
    # Calculate metrics
    accuracy = accuracy_score(true_relations, predicted_relations)
    
    # Get unique relations that actually appear in the data
    unique_true_relations = sorted(set(true_relations))
    unique_pred_relations = sorted(set(predicted_relations))
    
    # Debug information
    print(f"Debug: Found {len(unique_true_relations)} unique true relations: {unique_true_relations[:10]}...")
    print(f"Debug: Found {len(unique_pred_relations)} unique predicted relations: {unique_pred_relations[:10]}...")
    print(f"Debug: Total samples: {len(true_relations)}")
    
    # Calculate precision, recall, f1 with proper handling of edge cases
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_relations, predicted_relations, 
            average='weighted', 
            zero_division=0
        )
        print(f"Debug: Successfully calculated precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}")
    except Exception as e:
        print(f"Warning: Error in precision/recall calculation: {e}")
        # Fallback to manual calculation
        precision = accuracy  # Simple fallback
        recall = accuracy
        f1 = accuracy
        print(f"Debug: Using fallback values: precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}")
    
    # Per-class metrics with only relations that actually appear
    unique_relations = sorted(set(true_relations + predicted_relations))
    target_names = [rel2id.get(i, f"rel_{i}") for i in unique_relations]
    
    try:
        class_report = classification_report(
            true_relations, predicted_relations, 
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )
    except Exception as e:
        print(f"Warning: Error in classification report: {e}")
        # Create a simple fallback report
        class_report = {
            'accuracy': accuracy,
            'weighted avg': {
                'precision': precision,
                'recall': recall,
                'f1-score': f1
            }
        }
    
    eval_time = time.time() - start_time
    print(f"Relation prediction evaluation completed in {format_time(eval_time)}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confidence_mean': np.mean(confidence_scores),
        'confidence_std': np.std(confidence_scores),
        'classification_report': class_report,
        'true_relations': true_relations,
        'predicted_relations': predicted_relations,
        'confidence_scores': confidence_scores
    }


def evaluate_head_corruption(model, predictor, g, test_triples, all_triples, 
                           entity2id, rel2id, device, hits_k=(1, 3, 10)):
    """Evaluate by corrupting head entities instead of tail entities.
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        g: DGL graph
        test_triples: Test triples
        all_triples: All known triples for filtering
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to compute on
        hits_k: List of K values for Hits@K
        
    Returns:
        Tuple of (MRR, Hits@K dictionary)
    """
    model.eval()
    predictor.eval()
    
    print("Starting head corruption evaluation...")
    start_time = time.time()
    
    # Create set of all known triples for filtering
    all_triple_set = set()
    for h, r, t in all_triples:
        all_triple_set.add((h, r, t))
    
    # Get embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
        rel_emb = predictor.rel_emb.weight.cpu().numpy()
    
    mrr_list = []
    hits_at_k = {k: 0 for k in hits_k}
    
    for h, r, t in tqdm(test_triples, desc="Evaluating (head corruption)"):
        # Get embeddings
        h_emb = entity_emb[h]
        r_emb = rel_emb[r]
        t_emb = entity_emb[t]
        
        # Score for positive triple
        pos_score = np.sum(h_emb * r_emb * t_emb)
        
        # Generate negative scores by corrupting head
        neg_scores = []
        for neg_h in range(len(entity_emb)):
            if neg_h == h:
                continue
            
            # Filter: skip if (neg_h, r, t) is a known positive triple
            if (neg_h, r, t) in all_triple_set:
                continue
            
            neg_h_emb = entity_emb[neg_h]
            neg_score = np.sum(neg_h_emb * r_emb * t_emb)
            neg_scores.append(neg_score)
        
        # Calculate ranking
        all_scores = [pos_score] + neg_scores
        rank = 1
        for score in all_scores[1:]:
            if score > pos_score:
                rank += 1
        
        # Calculate MRR and Hits@K
        mrr_list.append(1.0 / rank)
        for k in hits_k:
            if rank <= k:
                hits_at_k[k] += 1
    
    # Calculate final metrics
    mrr = np.mean(mrr_list)
    hits_at_k = {k: v / len(test_triples) for k, v in hits_at_k.items()}
    
    eval_time = time.time() - start_time
    print(f"Head corruption evaluation completed in {format_time(eval_time)}")
    
    return mrr, hits_at_k


def evaluate_both_corruptions(model, predictor, g, test_triples, all_triples, 
                             entity2id, rel2id, device, hits_k=(1, 3, 10)):
    """Evaluate using both head and tail corruption.
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        g: DGL graph
        test_triples: Test triples
        all_triples: All known triples for filtering
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to compute on
        hits_k: List of K values for Hits@K
        
    Returns:
        Tuple of (tail_MRR, tail_Hits@K, head_MRR, head_Hits@K)
    """
    print("Evaluating with both head and tail corruption...")
    
    # Tail corruption evaluation
    tail_mrr, tail_hits = evaluate_filtered(
        model, predictor, g, test_triples, all_triples,
        entity2id, rel2id, device, hits_k
    )
    
    # Head corruption evaluation
    head_mrr, head_hits = evaluate_head_corruption(
        model, predictor, g, test_triples, all_triples,
        entity2id, rel2id, device, hits_k
    )
    
    return tail_mrr, tail_hits, head_mrr, head_hits


def print_evaluation_results(mrr, hits_at_k, split_name="Test"):
    """Print evaluation results in a formatted way.
    
    Args:
        mrr: Mean Reciprocal Rank
        hits_at_k: Dictionary of Hits@K values
        split_name: Name of the data split being evaluated
    """
    print(f"\n=== {split_name} Results ===")
    print(f"MRR: {mrr:.4f}")
    for k, v in hits_at_k.items():
        print(f"Hits@{k}: {v:.4f}")


def print_relation_prediction_results(results):
    """Print relation prediction evaluation results.
    
    Args:
        results: Dictionary of evaluation results
    """
    print("\n=== Relation Prediction Results ===")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1_score']:.4f}")
    print(f"Confidence: {results['confidence_mean']:.4f} ± {results['confidence_std']:.4f}")
    
    # Print top-5 most confident predictions
    confidence_scores = results['confidence_scores']
    predicted_relations = results['predicted_relations']
    true_relations = results['true_relations']
    
    # Sort by confidence
    sorted_indices = np.argsort(confidence_scores)[::-1]
    
    print("\nTop-5 Most Confident Predictions:")
    print("Predicted | True | Confidence | Correct")
    print("-" * 40)
    
    for i in range(min(5, len(sorted_indices))):
        idx = sorted_indices[i]
        pred_rel = predicted_relations[idx]
        true_rel = true_relations[idx]
        confidence = confidence_scores[idx]
        correct = "✓" if pred_rel == true_rel else "✗"
        
        print(f"{pred_rel:9d} | {true_rel:4d} | {confidence:10.4f} | {correct}")


def print_comprehensive_results(tail_mrr, tail_hits, head_mrr, head_hits):
    """Print comprehensive evaluation results.
    
    Args:
        tail_mrr: MRR for tail corruption
        tail_hits: Hits@K for tail corruption
        head_mrr: MRR for head corruption
        head_hits: Hits@K for head corruption
    """
    print("\n" + "="*50)
    print("COMPREHENSIVE EVALUATION RESULTS")
    print("="*50)
    
    print("\n--- Tail Corruption ---")
    print(f"MRR: {tail_mrr:.4f}")
    for k, v in tail_hits.items():
        print(f"Hits@{k}: {v:.4f}")
    
    print("\n--- Head Corruption ---")
    print(f"MRR: {head_mrr:.4f}")
    for k, v in head_hits.items():
        print(f"Hits@{k}: {v:.4f}")
    
    # Average metrics
    avg_mrr = (tail_mrr + head_mrr) / 2
    print(f"\n--- Average ---")
    print(f"Average MRR: {avg_mrr:.4f}")
    
    print("="*50)


def evaluate_relation_prediction_with_uncertainty(model, relation_predictor, g, test_triples,
                                                 entity2id, rel2id, device, num_samples=None,
                                                 confidence_threshold=0.8, entropy_threshold=0.5):
    """Evaluate relation prediction with uncertainty detection.
    
    Args:
        model: RGCN model
        relation_predictor: Relation predictor
        g: DGL graph
        test_triples: Test triples
        entity2id: Entity ID mapping
        rel2id: Relation ID mapping
        device: Device to run on
        num_samples: Number of samples to evaluate (None for all)
        confidence_threshold: Minimum confidence for reliable predictions
        entropy_threshold: Maximum entropy for reliable predictions
        
    Returns:
        Dictionary with evaluation results including uncertainty metrics
    """
    print(f"Evaluating relation prediction with uncertainty detection...")
    print(f"Confidence threshold: {confidence_threshold}, Entropy threshold: {entropy_threshold}")
    
    if num_samples is not None:
        indices = np.random.choice(len(test_triples), min(num_samples, len(test_triples)), replace=False)
        test_triples = test_triples[indices]
    
    true_relations = []
    predicted_relations = []
    confidence_scores = []
    entropy_scores = []
    uncertainty_flags = []
    
    # Get entity embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    for h, r, t in test_triples:
        if h < len(entity_emb) and t < len(entity_emb):
            h_emb = torch.tensor(entity_emb[h], device=device)
            t_emb = torch.tensor(entity_emb[t], device=device)
            
            # Get uncertainty metrics
            uncertainty = relation_predictor.get_prediction_uncertainty(h_emb, t_emb)
            
            # Get prediction
            predicted_rels, confidences, is_uncertain, entropy = \
                relation_predictor.predict_relations_with_uncertainty(h_emb, t_emb, 
                                                                   confidence_threshold, entropy_threshold)
            
            true_relations.append(r)
            
            if predicted_rels:
                predicted_relations.append(predicted_rels[0])
                confidence_scores.append(uncertainty['confidence'])
                entropy_scores.append(entropy)
                uncertainty_flags.append(is_uncertain)
            else:
                # No confident prediction (uncertain case)
                predicted_relations.append(-1)  # Special marker for uncertain
                confidence_scores.append(uncertainty['confidence'])
                entropy_scores.append(entropy)
                uncertainty_flags.append(True)
    
    # Calculate metrics
    total_samples = len(true_relations)
    uncertain_count = sum(uncertainty_flags)
    confident_count = total_samples - uncertain_count
    
    # Calculate accuracy only for confident predictions
    confident_correct = 0
    for i, (true_rel, pred_rel) in enumerate(zip(true_relations, predicted_relations)):
        if not uncertainty_flags[i] and pred_rel == true_rel:
            confident_correct += 1
    
    confident_accuracy = confident_correct / confident_count if confident_count > 0 else 0.0
    
    # Calculate overall metrics
    overall_accuracy = sum(1 for t, p in zip(true_relations, predicted_relations) if t == p) / total_samples
    
    # Calculate average confidence and entropy
    avg_confidence = np.mean(confidence_scores)
    avg_entropy = np.mean(entropy_scores)
    
    # Calculate margin (difference between top 2 predictions)
    margins = []
    for h, r, t in test_triples:
        if h < len(entity_emb) and t < len(entity_emb):
            h_emb = torch.tensor(entity_emb[h], device=device)
            t_emb = torch.tensor(entity_emb[t], device=device)
            uncertainty = relation_predictor.get_prediction_uncertainty(h_emb, t_emb)
            margins.append(uncertainty['margin'])
    
    avg_margin = np.mean(margins) if margins else 0.0
    
    results = {
        'total_samples': total_samples,
        'confident_predictions': confident_count,
        'uncertain_predictions': uncertain_count,
        'uncertainty_rate': uncertain_count / total_samples,
        'overall_accuracy': overall_accuracy,
        'confident_accuracy': confident_accuracy,
        'average_confidence': avg_confidence,
        'average_entropy': avg_entropy,
        'average_margin': avg_margin,
        'confidence_threshold': confidence_threshold,
        'entropy_threshold': entropy_threshold,
        'true_relations': true_relations,
        'predicted_relations': predicted_relations,
        'confidence_scores': confidence_scores,
        'entropy_scores': entropy_scores,
        'uncertainty_flags': uncertainty_flags
    }
    
    return results


def print_uncertainty_evaluation_results(results, id2rel):
    """Print uncertainty evaluation results.
    
    Args:
        results: Dictionary of evaluation results
        id2rel: Mapping from relation IDs to names
    """
    print(f"\n=== RELATION PREDICTION WITH UNCERTAINTY DETECTION ===")
    print(f"Total samples: {results['total_samples']}")
    print(f"Confident predictions: {results['confident_predictions']} ({results['confident_predictions']/results['total_samples']*100:.1f}%)")
    print(f"Uncertain predictions: {results['uncertain_predictions']} ({results['uncertain_predictions']/results['total_samples']*100:.1f}%)")
    print(f"Uncertainty rate: {results['uncertainty_rate']:.4f}")
    print(f"Overall accuracy: {results['overall_accuracy']:.4f}")
    print(f"Confident predictions accuracy: {results['confident_accuracy']:.4f}")
    print(f"Average confidence: {results['average_confidence']:.4f}")
    print(f"Average entropy: {results['average_entropy']:.4f}")
    print(f"Average margin: {results['average_margin']:.4f}")
    print(f"Confidence threshold: {results['confidence_threshold']}")
    print(f"Entropy threshold: {results['entropy_threshold']}")
    
    # Show some examples
    print(f"\nExample predictions:")
    print("True | Predicted | Confidence | Entropy | Uncertain")
    print("-" * 70)
    
    for i in range(min(10, len(results['true_relations']))):
        true_rel = results['true_relations'][i]
        pred_rel = results['predicted_relations'][i]
        confidence = results['confidence_scores'][i]
        entropy = results['entropy_scores'][i]
        uncertain = results['uncertainty_flags'][i]
        
        true_name = id2rel.get(true_rel, f"rel_{true_rel}")
        if pred_rel == -1:
            pred_name = "UNCERTAIN"
        else:
            pred_name = id2rel.get(pred_rel, f"rel_{pred_rel}")
        
        uncertain_marker = "✓" if uncertain else " "
        print(f"{true_name:15s} | {pred_name:15s} | {confidence:9.4f} | {entropy:7.4f} | {uncertain_marker}")
    
    print("-" * 70)
    
    # Uncertainty distribution analysis
    print(f"\nUncertainty Distribution:")
    confidence_ranges = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    entropy_ranges = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 2.0)]
    
    print("Confidence ranges:")
    for low, high in confidence_ranges:
        count = sum(1 for c in results['confidence_scores'] if low <= c < high)
        percentage = count / len(results['confidence_scores']) * 100
        print(f"  {low:.1f}-{high:.1f}: {count} samples ({percentage:.1f}%)")
    
    print("Entropy ranges:")
    for low, high in entropy_ranges:
        count = sum(1 for e in results['entropy_scores'] if low <= e < high)
        percentage = count / len(results['entropy_scores']) * 100
        print(f"  {low:.1f}-{high:.1f}: {count} samples ({percentage:.1f}%)")


def export_relation_predictions_to_csv(results, id2rel, output_dir="relation_predictions"):
    """Export relation prediction results to a CSV file.
    
    Args:
        results: Dictionary of evaluation results from evaluate_relation_prediction_with_uncertainty
        id2rel: Mapping from relation IDs to names
        output_dir: Directory to save the CSV file
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    filename = os.path.join(output_dir, "relation_predictions.csv")
    
    with open(filename, "w", newline="") as f:
        fieldnames = ["Sample ID", "True Relation", "Predicted Relation", "Confidence", "Entropy", "Uncertainty"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        for i, (true_rel, pred_rel, confidence, entropy, uncertain) in enumerate(
            zip(results['true_relations'], results['predicted_relations'], 
                results['confidence_scores'], results['entropy_scores'], results['uncertainty_flags'])
        ):
            true_name = id2rel.get(true_rel, f"rel_{true_rel}")
            if pred_rel == -1:
                pred_name = "UNCERTAIN"
            else:
                pred_name = id2rel.get(pred_rel, f"rel_{pred_rel}")
            
            writer.writerow({
                "Sample ID": i,
                "True Relation": true_name,
                "Predicted Relation": pred_name,
                "Confidence": confidence,
                "Entropy": entropy,
                "Uncertainty": uncertain
            })
    
    print(f"\nRelation predictions exported to {filename}")


def export_comprehensive_predictions_to_csv(model, relation_predictor, g, test_triples, 
                                          entity2id, rel2id, device, data_path, 
                                          output_dir="comprehensive_predictions", 
                                          top_k_values=[3]):
    """Export comprehensive relation prediction results to a CSV file.
    
    Args:
        model: RGCN model
        relation_predictor: Relation predictor
        g: DGL graph
        test_triples: Test triples
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        id2rel: Relation ID to name mapping
        device: Device to run on
        output_dir: Directory to save the CSV file
        top_k_values: List of K values for top-K predictions
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    filename = os.path.join(output_dir, "comprehensive_relation_predictions.csv")
    
    print(f"Generating comprehensive predictions CSV...")
    
    # Load entity and relation mappings directly from dict files to ensure correct indexing
    id2entity = {}
    id2rel = {}
    
    # Load entity mappings from entities.dict
    entity_file = os.path.join(data_path, 'entities.dict')
    with open(entity_file, 'r') as f:
        for line in f:
            eid, entity = line.strip().split('\t')
            eid = int(eid)
            id2entity[eid] = entity
    
    # Load relation mappings from relations.dict
    rel_file = os.path.join(data_path, 'relations.dict')
    with open(rel_file, 'r') as f:
        for line in f:
            rid, rel = line.strip().split('\t')
            rid = int(rid)
            id2rel[rid] = rel
    
    print(f"Loaded {len(id2entity)} entities and {len(id2rel)} relations directly from dict files")
    
    # Get entity embeddings
    with torch.no_grad():
        entity_emb = model().cpu().numpy()
    
    with open(filename, "w", newline="") as f:
        # Define comprehensive fieldnames
        fieldnames = [
            "Sample_ID", "Head_Entity_ID", "Head_Entity_Name", "Tail_Entity_ID", "Tail_Entity_Name", 
            "True_Relation", "True_Relation_Name", "Predicted_Relation", "Predicted_Relation_Name",
            "Confidence", "Entropy", "Margin", "Is_Uncertain",
            "Top_3_Predictions", "Top_3_Confidences", "Top_3_Names"
        ]
        
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for i, (h, r, t) in enumerate(tqdm(test_triples, desc="Generating predictions")):
            if h < len(entity_emb) and t < len(entity_emb):
                h_emb = torch.tensor(entity_emb[h], device=device)
                t_emb = torch.tensor(entity_emb[t], device=device)
                
                # Get uncertainty metrics
                uncertainty = relation_predictor.get_prediction_uncertainty(h_emb, t_emb)
                
                # Get top-3 predictions
                top_k_rel, top_k_conf, filtered_rel, filtered_conf = relation_predictor.predict_top_k_relations(h_emb, t_emb, k=3)
                
                # Get single prediction
                pred_rel, confidence = relation_predictor.predict_relation(h_emb, t_emb)
                
                # Determine if uncertain
                is_uncertain = (confidence < 0.8) or (uncertainty['entropy'] > 0.5)
                
                # Create row data
                row_data = {
                    "Sample_ID": i,
                    "Head_Entity_ID": h,
                    "Head_Entity_Name": id2entity.get(h, f"entity_{h}"),
                    "Tail_Entity_ID": t,
                    "Tail_Entity_Name": id2entity.get(t, f"entity_{t}"),
                    "True_Relation": r,
                    "True_Relation_Name": id2rel.get(r, f"rel_{r}"),
                    "Predicted_Relation": pred_rel,
                    "Predicted_Relation_Name": id2rel.get(pred_rel, f"rel_{pred_rel}"),
                    "Confidence": confidence,
                    "Entropy": uncertainty['entropy'],
                    "Margin": uncertainty['margin'],
                    "Is_Uncertain": is_uncertain,
                    "Top_3_Predictions": str(top_k_rel),
                    "Top_3_Confidences": str(top_k_conf),
                    "Top_3_Names": str([id2rel.get(rel_id, f"rel_{rel_id}") for rel_id in top_k_rel])
                }
                
                writer.writerow(row_data)
    
    print(f"\nComprehensive predictions exported to {filename}")
    print(f"Total samples: {len(test_triples)}")
    print(f"CSV file size: {os.path.getsize(filename) / 1024:.1f} KB")
    
    return filename
