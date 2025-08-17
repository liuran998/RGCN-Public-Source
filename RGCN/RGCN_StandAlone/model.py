#!/usr/bin/env python3
"""
RGCN model and predictors for link prediction and relation learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn
import numpy as np


class RGCNLayer(nn.Module):
    """RGCN layer using DGL's built-in implementation."""
    
    def __init__(self, in_feat, out_feat, num_rels, num_bases, activation=None, 
                 self_loop=False, dropout=0.0, layer_norm=False):
        """Initialize RGCN layer.
        
        Args:
            in_feat: Input feature dimension
            out_feat: Output feature dimension
            num_rels: Number of relation types
            num_bases: Number of bases for basis decomposition
            activation: Activation function
            self_loop: Whether to use self loops
            dropout: Dropout rate
            layer_norm: Whether to use layer normalization
        """
        super(RGCNLayer, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.num_rels = num_rels
        self.num_bases = num_bases
        self.activation = activation
        self.self_loop = self_loop
        self.dropout = dropout
        self.layer_norm = layer_norm
        
        # Use DGL's built-in RGCN layer
        self.rgcn_layer = dglnn.RelGraphConv(
            in_feat, out_feat, num_rels, num_bases=num_bases,
            regularizer='basis', self_loop=self_loop, dropout=dropout
        )
        
        if layer_norm:
            self.layer_norm = nn.LayerNorm(out_feat)
        else:
            self.layer_norm = None
    
    def forward(self, g, feat, etype):
        """Forward pass.
        
        Args:
            g: DGL graph
            feat: Node features
            etype: Edge types
            
        Returns:
            Updated node features
        """
        out = self.rgcn_layer(g, feat, etype)
        
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        
        if self.activation is not None:
            out = self.activation(out)
        
        return out


class RGCNModel(nn.Module):
    """RGCN model for link prediction and relation learning."""
    
    def __init__(self, g, h_dim, out_dim, num_bases, num_layers, dropout=0.0, 
                 use_self_loop=False, layer_norm=False):
        """Initialize RGCN model.
        
        Args:
            g: DGL graph
            h_dim: Hidden dimension
            out_dim: Output dimension
            num_bases: Number of bases for basis decomposition
            num_layers: Number of RGCN layers
            dropout: Dropout rate
            use_self_loop: Whether to use self loops
            layer_norm: Whether to use layer normalization
        """
        super(RGCNModel, self).__init__()
        self.g = g
        self.h_dim = h_dim
        self.out_dim = out_dim
        self.num_bases = num_bases
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_self_loop = use_self_loop
        self.layer_norm = layer_norm
        
        # Get number of relations
        self.num_rels = len(g.etypes)
        
        # Entity embeddings
        self.entity_emb = nn.Embedding(g.number_of_nodes('entity'), h_dim)
        nn.init.xavier_uniform_(self.entity_emb.weight, gain=nn.init.calculate_gain('relu'))
        
        # RGCN layers
        self.layers = nn.ModuleList()
        
        # Input layer
        self.layers.append(
            RGCNLayer(h_dim, h_dim, self.num_rels, num_bases, 
                     activation=F.relu, self_loop=use_self_loop, 
                     dropout=dropout, layer_norm=layer_norm)
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(
                RGCNLayer(h_dim, h_dim, self.num_rels, num_bases,
                         activation=F.relu, self_loop=use_self_loop,
                         dropout=dropout, layer_norm=layer_norm)
            )
        
        # Output layer
        self.layers.append(
            RGCNLayer(h_dim, out_dim, self.num_rels, num_bases,
                     activation=None, self_loop=use_self_loop,
                     dropout=0.0, layer_norm=False)
        )
    
    def forward(self, blocks=None):
        """Forward pass.
        
        Args:
            blocks: List of DGL blocks for minibatch training
            
        Returns:
            Node embeddings
        """
        if blocks is None:
            # Full graph forward
            h = self.entity_emb.weight
            for layer in self.layers:
                h = layer(self.g, h, self.g.edata['etype'])
            return h
        else:
            # Minibatch forward
            h = self.entity_emb(blocks[0].srcdata[dgl.NID]['entity'])
            for layer, block in zip(self.layers, blocks):
                h = layer(block, h, block.edata['etype'])
            return h


class DistMultPredictor(nn.Module):
    """DistMult scoring function for link prediction."""
    
    def __init__(self, num_rels, emb_dim):
        """Initialize DistMult predictor.
        
        Args:
            num_rels: Number of relation types
            emb_dim: Embedding dimension
        """
        super(DistMultPredictor, self).__init__()
        self.num_rels = num_rels
        self.emb_dim = emb_dim
        
        # Relation embeddings
        self.rel_emb = nn.Embedding(num_rels, emb_dim)
        nn.init.xavier_uniform_(self.rel_emb.weight, gain=nn.init.calculate_gain('relu'))
    
    def forward(self, head, rel, tail):
        """Compute DistMult score: (h * r) * t.
        
        Args:
            head: Head entity embeddings
            rel: Relation IDs
            tail: Tail entity embeddings
            
        Returns:
            DistMult scores
        """
        rel_emb = self.rel_emb(rel)
        score = (head * rel_emb * tail).sum(dim=-1)
        return score
    
    def score_triple(self, head_emb, rel_id, tail_emb):
        """Score a single triple.
        
        Args:
            head_emb: Head entity embedding
            rel_id: Relation ID
            tail_emb: Tail entity embedding
            
        Returns:
            Triple score
        """
        rel_emb = self.rel_emb(torch.tensor([rel_id], device=head_emb.device))
        score = (head_emb * rel_emb * tail_emb).sum(dim=-1)
        return score


class RelationPredictor(nn.Module):
    """Predictor for relation learning (predicting relations between entities)."""
    
    def __init__(self, num_rels, emb_dim, hidden_dim=None):
        """Initialize relation predictor.
        
        Args:
            num_rels: Number of relation types
            emb_dim: Entity embedding dimension
            hidden_dim: Hidden dimension for MLP (default: emb_dim)
        """
        super(RelationPredictor, self).__init__()
        self.num_rels = num_rels
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim if hidden_dim else emb_dim
        
        # MLP for relation prediction: [h; t] -> hidden -> num_rels
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim // 2, num_rels)
        )
        
        # Initialize weights
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('relu'))
    
    def forward(self, head, tail):
        """Predict relation probabilities between head and tail entities.
        
        Args:
            head: Head entity embeddings
            tail: Tail entity embeddings
            
        Returns:
            Relation logits (unnormalized probabilities)
        """
        # Concatenate head and tail embeddings
        combined = torch.cat([head, tail], dim=-1)
        
        # Pass through MLP
        logits = self.mlp(combined)
        
        return logits
    
    def predict_relation(self, head_emb, tail_emb):
        """Predict the most likely relation between two entities.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding
            
        Returns:
            Tuple of (predicted_relation_id, confidence_score)
        """
        with torch.no_grad():
            logits = self.forward(head_emb.unsqueeze(0), tail_emb.unsqueeze(0))
            probs = F.softmax(logits, dim=-1)
            predicted_rel = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, predicted_rel].item()
            
        return predicted_rel, confidence
    
    def predict_top_k_relations(self, head_emb, tail_emb, k=5, confidence_threshold=0.1):
        """Predict top-K most likely relations with confidence scores.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding
            k: Number of top relations to return
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Tuple of (relation_ids, confidence_scores, filtered_relations, filtered_confidences)
        """
        with torch.no_grad():
            logits = self.forward(head_emb.unsqueeze(0), tail_emb.unsqueeze(0))
            probs = F.softmax(logits, dim=-1)
            
            # Get top-k relations
            top_k_probs, top_k_indices = torch.topk(probs, min(k, self.num_rels), dim=-1)
            
            # Convert to lists
            relation_ids = top_k_indices.squeeze(0).cpu().numpy()
            confidence_scores = top_k_probs.squeeze(0).cpu().numpy()
            
            # Filter by confidence threshold
            mask = confidence_scores >= confidence_threshold
            filtered_relations = relation_ids[mask]
            filtered_confidences = confidence_scores[mask]
            
        return relation_ids, confidence_scores, filtered_relations, filtered_confidences
    
    def predict_relations_with_threshold(self, head_emb, tail_emb, confidence_threshold=0.5):
        """Predict all relations above a confidence threshold.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Tuple of (relation_ids, confidence_scores)
        """
        with torch.no_grad():
            logits = self.forward(head_emb.unsqueeze(0), tail_emb.unsqueeze(0))
            probs = F.softmax(logits, dim=-1)
            
            # Find relations above threshold
            mask = probs.squeeze(0) >= confidence_threshold
            relation_ids = torch.where(mask)[0].cpu().numpy()
            confidence_scores = probs.squeeze(0)[mask].cpu().numpy()
            
            # Sort by confidence (descending)
            sorted_indices = np.argsort(confidence_scores)[::-1]
            relation_ids = relation_ids[sorted_indices]
            confidence_scores = confidence_scores[sorted_indices]
            
        return relation_ids, confidence_scores
    
    def get_relation_probabilities(self, head_emb, tail_emb):
        """Get probability distribution over all relations.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding
            
        Returns:
            Tuple of (relation_ids, probabilities)
        """
        with torch.no_grad():
            logits = self.forward(head_emb.unsqueeze(0), tail_emb.unsqueeze(0))
            probs = F.softmax(logits, dim=-1)
            
            relation_ids = torch.arange(self.num_rels)
            probabilities = probs.squeeze(0).cpu().numpy()
            
        return relation_ids, probabilities
    
    def predict_relations_with_uncertainty(self, head_emb, tail_emb, confidence_threshold=0.8, entropy_threshold=0.5):
        """Predict relations with uncertainty detection for 'no relation' scenarios.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding  
            confidence_threshold: Minimum confidence for reliable predictions
            entropy_threshold: Maximum entropy for reliable predictions
            
        Returns:
            Tuple of (predicted_relations, confidence_scores, is_uncertain, entropy)
        """
        # Get logits and convert to probabilities
        logits = self.forward(head_emb, tail_emb)
        probabilities = torch.softmax(logits, dim=-1)
        
        # Calculate entropy as measure of uncertainty
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8))
        
        # Get top prediction confidence
        max_prob, max_idx = torch.max(probabilities, dim=-1)
        confidence = max_prob.item()
        
        # Determine if prediction is uncertain
        is_uncertain = (confidence < confidence_threshold) or (entropy > entropy_threshold)
        
        if is_uncertain:
            # Return empty predictions for uncertain cases
            return [], [], True, entropy.item()
        else:
            # Return confident predictions
            predicted_relations = [max_idx.item()]
            confidence_scores = [confidence]
            return predicted_relations, confidence_scores, False, entropy.item()
    
    def get_prediction_uncertainty(self, head_emb, tail_emb):
        """Get prediction uncertainty metrics.
        
        Args:
            head_emb: Head entity embedding
            tail_emb: Tail entity embedding
            
        Returns:
            Dictionary with uncertainty metrics
        """
        logits = self.forward(head_emb, tail_emb)
        probabilities = torch.softmax(logits, dim=-1)
        
        # Calculate various uncertainty metrics
        max_prob, max_idx = torch.max(probabilities, dim=-1)
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8))
        
        # Calculate margin (difference between top 2 predictions)
        sorted_probs, _ = torch.sort(probabilities, descending=True)
        margin = (sorted_probs[0] - sorted_probs[1]).item() if len(sorted_probs) > 1 else 0.0
        
        # Calculate prediction confidence
        confidence = max_prob.item()
        
        return {
            'confidence': confidence,
            'entropy': entropy.item(),
            'margin': margin,
            'max_probability': max_prob.item(),
            'second_probability': sorted_probs[1].item() if len(sorted_probs) > 1 else 0.0,
            'is_uncertain': confidence < 0.8 or entropy > 0.5
        }


def create_rgcn_model(g, h_dim, out_dim, num_bases, num_layers, dropout=0.0, 
                       use_self_loop=False, layer_norm=False):
    """Create RGCN model with given parameters.
    
    Args:
        g: DGL graph
        h_dim: Hidden dimension
        out_dim: Output dimension
        num_bases: Number of bases
        num_layers: Number of layers
        dropout: Dropout rate
        use_self_loop: Whether to use self loops
        layer_norm: Whether to use layer normalization
        
    Returns:
        RGCN model
    """
    return RGCNModel(
        g=g, h_dim=h_dim, out_dim=out_dim, num_bases=num_bases,
        num_layers=num_layers, dropout=dropout,
        use_self_loop=use_self_loop, layer_norm=layer_norm
    )


def create_distmult_predictor(num_rels, emb_dim):
    """Create DistMult predictor with given parameters.
    
    Args:
        num_rels: Number of relation types
        emb_dim: Embedding dimension
        
    Returns:
        DistMult predictor
    """
    return DistMultPredictor(num_rels=num_rels, emb_dim=emb_dim)


def create_relation_predictor(num_rels, emb_dim, hidden_dim=None):
    """Create relation predictor with given parameters.
    
    Args:
        num_rels: Number of relation types
        emb_dim: Entity embedding dimension
        hidden_dim: Hidden dimension for MLP
        
    Returns:
        Relation predictor
    """
    return RelationPredictor(num_rels=num_rels, emb_dim=emb_dim, hidden_dim=hidden_dim)
