#!/usr/bin/env python3
"""
Data loading and preprocessing for RGCN link prediction and relation learning.
"""

import os
import numpy as np
import torch
import dgl


class UMLSDataLoader:
    """Data loader for UMLS dataset supporting both link prediction and relation learning."""
    
    def __init__(self, data_path):
        """Initialize the data loader.
        
        Args:
            data_path: Path to UMLS dataset directory
        """
        self.data_path = data_path
        self.entity2id = {}
        self.rel2id = {}
        self.id2entity = {}
        self.id2rel = {}
        
        # Load data
        self._load_mappings()
        self._load_triples()
        self._create_graph()
    
    def _load_mappings(self):
        """Load entity and relation ID mappings."""
        print("Loading entity and relation mappings...")
        
        # Load entity mappings
        entity_file = os.path.join(self.data_path, 'entities.dict')
        with open(entity_file, 'r') as f:
            for line in f:
                eid, entity = line.strip().split('\t')
                eid = int(eid)
                self.entity2id[entity] = eid
                self.id2entity[eid] = entity
        
        # Load relation mappings
        rel_file = os.path.join(self.data_path, 'relations.dict')
        with open(rel_file, 'r') as f:
            for line in f:
                rid, rel = line.strip().split('\t')
                rid = int(rid)
                self.rel2id[rel] = rid
                self.id2rel[rid] = rel
        
        print(f"Loaded {len(self.entity2id)} entities and {len(self.rel2id)} relations")
    
    def _load_triples(self):
        """Load training, validation, and test triples."""
        print("Loading triples...")
        
        # Load training triples
        train_file = os.path.join(self.data_path, 'train.txt')
        self.train_triples = self._load_triple_file(train_file)
        
        # Load validation triples
        valid_file = os.path.join(self.data_path, 'valid.txt')
        self.valid_triples = self._load_triple_file(valid_file)
        
        # Load test triples
        test_file = os.path.join(self.data_path, 'test.txt')
        self.test_triples = self._load_triple_file(test_file)
        
        print(f"Train: {len(self.train_triples)} triples")
        print(f"Valid: {len(self.valid_triples)} triples")
        print(f"Test: {len(self.test_triples)} triples")
    
    def _load_triple_file(self, file_path):
        """Load triples from a file.
        
        Args:
            file_path: Path to triple file
            
        Returns:
            Numpy array of triples (N, 3)
        """
        triples = []
        with open(file_path, 'r') as f:
            for line in f:
                h, r, t = line.strip().split('\t')
                h_id = self.entity2id[h]
                r_id = self.rel2id[r]
                t_id = self.entity2id[t]
                triples.append([h_id, r_id, t_id])
        return np.array(triples, dtype=np.int64)
    
    def _create_graph(self):
        """Create DGL heterogeneous graph from training triples."""
        print("Creating DGL graph...")
        
        # Create heterogeneous graph
        self.graph = dgl.heterograph({
            ('entity', 'rel', 'entity'): (self.train_triples[:, 0], self.train_triples[:, 2])
        })
        
        # Add edge types
        self.graph.edata['etype'] = torch.tensor(self.train_triples[:, 1], dtype=torch.long)
        
        print(f"Graph created with {self.graph.number_of_nodes('entity')} entities")
    
    def get_data(self):
        """Get all data components.
        
        Returns:
            Tuple of (graph, train_triples, valid_triples, test_triples, 
                     num_entities, num_rels, entity2id, rel2id)
        """
        return (
            self.graph,
            self.train_triples,
            self.valid_triples,
            self.test_triples,
            len(self.entity2id),
            len(self.rel2id),
            self.entity2id,
            self.rel2id
        )
    
    def get_all_triples(self):
        """Get all triples for filtering during evaluation.
        
        Returns:
            Numpy array of all triples
        """
        return np.vstack([self.train_triples, self.valid_triples, self.test_triples])
    
    def create_relation_prediction_dataset(self, triples, num_neg=1):
        """Create dataset for relation prediction task.
        
        Args:
            triples: Positive triples
            num_neg: Number of negative relation samples per positive
            
        Returns:
            Tuple of (head_entities, tail_entities, positive_relations, negative_relations)
        """
        head_entities = []
        tail_entities = []
        positive_relations = []
        negative_relations = []
        
        for h, r, t in triples:
            # Add positive sample
            head_entities.append(h)
            tail_entities.append(t)
            positive_relations.append(r)
            
            # Add negative samples
            for _ in range(num_neg):
                neg_r = np.random.randint(0, len(self.rel2id))
                while neg_r == r:  # Make sure it's different from positive
                    neg_r = np.random.randint(0, len(self.rel2id))
                
                head_entities.append(h)
                tail_entities.append(t)
                positive_relations.append(r)
                negative_relations.append(neg_r)
        
        return (
            np.array(head_entities, dtype=np.int64),
            np.array(tail_entities, dtype=np.int64),
            np.array(positive_relations, dtype=np.int64),
            np.array(negative_relations, dtype=np.int64)
        )
    
    def get_relation_prediction_batches(self, triples, batch_size, num_neg=1, shuffle=True):
        """Get batches for relation prediction training.
        
        Args:
            triples: Positive triples
            batch_size: Batch size
            num_neg: Number of negative samples per positive
            shuffle: Whether to shuffle data
            
        Yields:
            Batches of (head_entities, tail_entities, positive_relations, negative_relations)
        """
        # Create relation prediction dataset
        h_entities, t_entities, pos_rels, neg_rels = self.create_relation_prediction_dataset(
            triples, num_neg
        )
        
        if shuffle:
            indices = np.random.permutation(len(h_entities))
        else:
            indices = np.arange(len(h_entities))
        
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            yield (
                h_entities[batch_indices],
                t_entities[batch_indices],
                pos_rels[batch_indices],
                neg_rels[batch_indices] if len(neg_rels) > 0 else None
            )
    
    def get_entity_embeddings(self, model, device):
        """Get entity embeddings from the model.
        
        Args:
            model: RGCN model
            device: Device to compute on
            
        Returns:
            Numpy array of entity embeddings
        """
        model.eval()
        with torch.no_grad():
            entity_emb = model().cpu().numpy()
        return entity_emb
    
    def get_relation_embeddings(self, predictor, device):
        """Get relation embeddings from the predictor.
        
        Args:
            predictor: DistMult predictor
            device: Device to compute on
            
        Returns:
            Numpy array of relation embeddings
        """
        predictor.eval()
        with torch.no_grad():
            rel_emb = predictor.rel_emb.weight.cpu().numpy()
        return rel_emb
    
    def get_triple_batch(self, triples, batch_size, shuffle=True):
        """Get batches of triples for training.
        
        Args:
            triples: Array of triples
            batch_size: Batch size
            shuffle: Whether to shuffle triples
            
        Yields:
            Batches of triples
        """
        if shuffle:
            indices = np.random.permutation(len(triples))
        else:
            indices = np.arange(len(triples))
        
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            yield triples[batch_indices]
    
    def get_entity_names(self, entity_ids):
        """Get entity names from entity IDs.
        
        Args:
            entity_ids: List of entity IDs
            
        Returns:
            List of entity names
        """
        return [self.id2entity.get(eid, f"Unknown_{eid}") for eid in entity_ids]
    
    def get_relation_names(self, rel_ids):
        """Get relation names from relation IDs.
        
        Args:
            rel_ids: List of relation IDs
            
        Returns:
            List of relation names
        """
        return [self.id2rel.get(rid, f"Unknown_{rid}") for rid in rel_ids]
    
    def get_relation_prediction_samples(self, num_samples=100):
        """Get random samples for relation prediction evaluation.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            List of (head_entity, tail_entity, true_relation) tuples
        """
        all_triples = self.get_all_triples()
        
        if len(all_triples) <= num_samples:
            return all_triples
        
        # Randomly sample triples
        indices = np.random.choice(len(all_triples), num_samples, replace=False)
        return all_triples[indices]
