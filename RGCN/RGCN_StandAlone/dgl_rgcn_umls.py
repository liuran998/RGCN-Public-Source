#!/usr/bin/env python3
"""
DGL-based RGCN implementation for link prediction on UMLS dataset.
Uses minibatch training and DistMult scoring function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import dgl
import dgl.nn as dglnn
import numpy as np
import argparse
import os
import time
from tqdm import tqdm


class RGCNLayer(nn.Module):
    """RGCN layer using DGL's built-in implementation."""
    
    def __init__(self, in_feat, out_feat, num_rels, num_bases, activation=None, 
                 self_loop=False, dropout=0.0, layer_norm=False):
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
        """Forward pass."""
        out = self.rgcn_layer(g, feat, etype)
        
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        
        if self.activation is not None:
            out = self.activation(out)
        
        return out


class RGCNModel(nn.Module):
    """RGCN model for link prediction."""
    
    def __init__(self, g, h_dim, out_dim, num_bases, num_layers, dropout=0.0, 
                 use_self_loop=False, layer_norm=False):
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
        """Forward pass."""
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
        super(DistMultPredictor, self).__init__()
        self.num_rels = num_rels
        self.emb_dim = emb_dim
        
        # Relation embeddings
        self.rel_emb = nn.Embedding(num_rels, emb_dim)
        nn.init.xavier_uniform_(self.rel_emb.weight, gain=nn.init.calculate_gain('relu'))
    
    def forward(self, head, rel, tail):
        """Compute DistMult score: (h * r) * t."""
        rel_emb = self.rel_emb(rel)
        score = (head * rel_emb * tail).sum(dim=-1)
        return score


def load_umls_data(data_path):
    """Load UMLS dataset and convert to DGL graph."""
    print(f"Loading UMLS dataset from {data_path}...")
    
    # Load entity and relation mappings
    entity2id = {}
    rel2id = {}
    
    with open(os.path.join(data_path, 'entities.dict'), 'r') as f:
        for line in f:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)
    
    with open(os.path.join(data_path, 'relations.dict'), 'r') as f:
        for line in f:
            rid, rel = line.strip().split('\t')
            rel2id[rel] = int(rid)
    
    # Load triples
    train_triples = []
    valid_triples = []
    test_triples = []
    
    with open(os.path.join(data_path, 'train.txt'), 'r') as f:
        for line in f:
            h, r, t = line.strip().split('\t')
            train_triples.append((entity2id[h], rel2id[r], entity2id[t]))
    
    with open(os.path.join(data_path, 'valid.txt'), 'r') as f:
        for line in f:
            h, r, t = line.strip().split('\t')
            valid_triples.append((entity2id[h], rel2id[r], entity2id[t]))
    
    with open(os.path.join(data_path, 'test.txt'), 'r') as f:
        for line in f:
            h, r, t = line.strip().split('\t')
            test_triples.append((entity2id[h], rel2id[r], entity2id[t]))
    
    # Convert to numpy arrays
    train_triples = np.array(train_triples, dtype=np.int64)
    valid_triples = np.array(valid_triples, dtype=np.int64)
    test_triples = np.array(test_triples, dtype=np.int64)
    
    # Create DGL graph
    num_entities = len(entity2id)
    num_rels = len(rel2id)
    
    # Create heterogeneous graph
    g = dgl.heterograph({
        ('entity', 'rel', 'entity'): (train_triples[:, 0], train_triples[:, 2])
    })
    
    # Add edge types
    g.edata['etype'] = torch.tensor(train_triples[:, 1], dtype=torch.long)
    
    print(f"UMLS: {num_entities} entities, {num_rels} relations")
    print(f"Train: {len(train_triples)} triples")
    print(f"Valid: {len(valid_triples)} triples")
    print(f"Test: {len(test_triples)} triples")
    
    return g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id


def negative_sampling(pos_triples, num_entities, num_neg=1):
    """Generate negative samples by corrupting tail entities."""
    neg_triples = []
    for triple in pos_triples:
        for _ in range(num_neg):
            # Corrupt tail entity
            neg_tail = np.random.randint(0, num_entities)
            while neg_tail == triple[2]:  # Make sure it's different from positive
                neg_tail = np.random.randint(0, num_entities)
            neg_triples.append([triple[0], triple[1], neg_tail])
    return np.array(neg_triples, dtype=np.int64)


def evaluate_filtered(model, predictor, g, test_triples, all_triples, entity2id, rel2id, device, hits_k=(1, 3, 10)):
    """Evaluate with filtered setting (remove known positive triples)."""
    model.eval()
    predictor.eval()
    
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
    
    return mrr, hits_at_k


def train_minibatch(model, predictor, g, train_triples, valid_triples, test_triples, 
                   all_triples, entity2id, rel2id, device, args):
    """Train the model using minibatch approach."""
    
    # Optimizer
    optimizer = optim.Adam(
        list(model.parameters()) + list(predictor.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )
    
    # Loss function
    criterion = nn.MarginRankingLoss(margin=args.margin)
    
    # Training loop
    print(f"Starting training for {args.n_epochs} epochs...")
    print(f"Batch size: {args.batch_size}, Learning rate: {args.lr}")
    
    best_val_mrr = 0.0
    best_epoch = -1
    checkpoint_path = f'best_dgl_rgcn_umls.pt'
    
    for epoch in range(args.n_epochs):
        model.train()
        predictor.train()
        
        # Shuffle training triples
        train_indices = np.random.permutation(len(train_triples))
        epoch_loss = 0.0
        num_batches = 0
        
        # Training batches
        for i in range(0, len(train_indices), args.batch_size):
            batch_indices = train_indices[i:i + args.batch_size]
            batch_triples = train_triples[batch_indices]
            
            # Generate negative samples
            neg_triples = negative_sampling(batch_triples, len(entity2id), args.num_neg)
            
            # Get embeddings
            entity_emb = model()
            
            # Positive triples
            pos_h = torch.tensor(batch_triples[:, 0], device=device)
            pos_r = torch.tensor(batch_triples[:, 1], device=device)
            pos_t = torch.tensor(batch_triples[:, 2], device=device)
            
            # Negative triples
            neg_h = torch.tensor(neg_triples[:, 0], device=device)
            neg_r = torch.tensor(neg_triples[:, 1], device=device)
            neg_t = torch.tensor(neg_triples[:, 2], device=device)
            
            # Get embeddings
            pos_h_emb = entity_emb[pos_h]
            pos_t_emb = entity_emb[pos_t]
            neg_h_emb = entity_emb[neg_h]
            neg_t_emb = entity_emb[neg_t]
            
            # Compute scores
            pos_scores = predictor(pos_h_emb, pos_r, pos_t_emb)
            neg_scores = predictor(neg_h_emb, neg_r, neg_t_emb)
            
            # Loss
            target = torch.ones_like(pos_scores)
            loss = criterion(pos_scores, neg_scores, target)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f}")
        
        # Validation every 10 epochs
        if (epoch + 1) % 10 == 0:
            print("Evaluating on validation set...")
            val_mrr, val_hits = evaluate_filtered(
                model, predictor, g, valid_triples, all_triples, 
                entity2id, rel2id, device
            )
            print(f"Validation MRR: {val_mrr:.4f}")
            for k, v in val_hits.items():
                print(f"Validation Hits@{k}: {v:.4f}")
            
            # Save best checkpoint
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_epoch = epoch
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'predictor_state_dict': predictor.state_dict(),
                    'epoch': epoch,
                    'val_mrr': val_mrr
                }, checkpoint_path)
                print(f"Best checkpoint saved at epoch {epoch}")
    
    # Load best checkpoint and evaluate on test set
    print("Loading best checkpoint and evaluating on test set...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    predictor.load_state_dict(checkpoint['predictor_state_dict'])
    
    test_mrr, test_hits = evaluate_filtered(
        model, predictor, g, test_triples, all_triples,
        entity2id, rel2id, device
    )
    
    print(f"\n=== Final Results ===")
    print(f"Test MRR: {test_mrr:.4f}")
    for k, v in test_hits.items():
        print(f"Test Hits@{k}: {v:.4f}")
    print(f"Best validation MRR: {best_val_mrr:.4f} at epoch {best_epoch}")
    
    return test_mrr, test_hits


def main():
    parser = argparse.ArgumentParser(description="DGL RGCN for UMLS link prediction")
    parser.add_argument("--data-path", type=str, default="data/UMLS", help="Path to UMLS dataset")
    parser.add_argument("--h-dim", type=int, default=100, help="Hidden dimension")
    parser.add_argument("--n-bases", type=int, default=4, help="Number of bases")
    parser.add_argument("--n-layers", type=int, default=2, help="Number of layers")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--n-epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--gpu", type=int, default=-1, help="GPU device ID")
    parser.add_argument("--margin", type=float, default=1.0, help="Margin for ranking loss")
    parser.add_argument("--num-neg", type=int, default=1, help="Number of negative samples")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay")
    parser.add_argument("--use-self-loop", action="store_true", help="Use self loop")
    parser.add_argument("--layer-norm", action="store_true", help="Use layer normalization")
    
    args = parser.parse_args()
    
    # Device setup
    device = f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load data
    g, train_triples, valid_triples, test_triples, num_entities, num_rels, entity2id, rel2id = load_umls_data(args.data_path)
    g = g.to(device)
    
    # Combine all triples for filtering
    all_triples = np.vstack([train_triples, valid_triples, test_triples])
    
    # Create model
    print(f"Creating RGCN model: h_dim={args.h_dim}, n_bases={args.n_bases}, n_layers={args.n_layers}")
    model = RGCNModel(
        g=g, h_dim=args.h_dim, out_dim=args.h_dim, num_bases=args.n_bases,
        num_layers=args.n_layers, dropout=args.dropout, 
        use_self_loop=args.use_self_loop, layer_norm=args.layer_norm
    ).to(device)
    
    # Create predictor
    predictor = DistMultPredictor(num_rels=num_rels, emb_dim=args.h_dim).to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in predictor.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Train and evaluate
    test_mrr, test_hits = train_minibatch(
        model, predictor, g, train_triples, valid_triples, test_triples,
        all_triples, entity2id, rel2id, device, args
    )
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
