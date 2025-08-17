#!/usr/bin/env python3
"""
Training functions for RGCN link prediction and relation learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import os
from tqdm import tqdm
from utils import negative_sampling, save_checkpoint, load_checkpoint, format_time
from evaluate import evaluate_filtered, print_evaluation_results, evaluate_relation_prediction, print_relation_prediction_results


class JointTrainer:
    """Trainer class for joint training of link prediction and relation learning."""
    
    def __init__(self, model, link_predictor, relation_predictor, g, train_triples, valid_triples, test_triples,
                 all_triples, entity2id, rel2id, device, args):
        """Initialize joint trainer.
        
        Args:
            model: RGCN model
            link_predictor: DistMult predictor for link prediction
            relation_predictor: Relation predictor for relation learning
            g: DGL graph
            train_triples: Training triples
            valid_triples: Validation triples
            test_triples: Test triples
            all_triples: All triples for filtering
            entity2id: Entity to ID mapping
            rel2id: Relation to ID mapping
            device: Device to train on
            args: Training arguments
        """
        self.model = model
        self.link_predictor = link_predictor
        self.relation_predictor = relation_predictor
        self.g = g
        self.train_triples = train_triples
        self.valid_triples = valid_triples
        self.test_triples = test_triples
        self.all_triples = all_triples
        self.entity2id = entity2id
        self.rel2id = rel2id
        self.device = device
        self.args = args
        
        # Training components
        self.optimizer = optim.Adam(
            list(model.parameters()) + list(link_predictor.parameters()) + list(relation_predictor.parameters()),
            lr=args.lr, weight_decay=args.weight_decay
        )
        
        # Loss functions
        self.link_criterion = nn.MarginRankingLoss(margin=args.margin)
        self.relation_criterion = nn.CrossEntropyLoss()
        
        # Training state
        self.best_val_mrr = 0.0
        self.best_epoch = -1
        self.checkpoint_path = f'{args.checkpoint_dir}/best_joint_rgcn_umls.pt'
        
        # Create checkpoint directory
        import os
        os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch with both tasks.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Tuple of (link_loss, relation_loss, total_loss)
        """
        self.model.train()
        self.link_predictor.train()
        self.relation_predictor.train()
        
        # Shuffle training triples
        train_indices = np.random.permutation(len(self.train_triples))
        link_loss_total = 0.0
        relation_loss_total = 0.0
        num_batches = 0
        
        # Training batches
        for i in range(0, len(train_indices), self.args.batch_size):
            batch_indices = train_indices[i:i + self.args.batch_size]
            batch_triples = self.train_triples[batch_indices]
            
            # Get embeddings
            entity_emb = self.model()
            
            # === Link Prediction Training ===
            # Generate negative samples
            neg_triples = negative_sampling(
                batch_triples, len(self.entity2id), self.args.num_neg
            )
            
            # Positive triples
            pos_h = torch.tensor(batch_triples[:, 0], device=self.device)
            pos_r = torch.tensor(batch_triples[:, 1], device=self.device)
            pos_t = torch.tensor(batch_triples[:, 2], device=self.device)
            
            # Negative triples
            neg_h = torch.tensor(neg_triples[:, 0], device=self.device)
            neg_r = torch.tensor(neg_triples[:, 1], device=self.device)
            neg_t = torch.tensor(neg_triples[:, 2], device=self.device)
            
            # Get embeddings
            pos_h_emb = entity_emb[pos_h]
            pos_t_emb = entity_emb[pos_t]
            neg_h_emb = entity_emb[neg_h]
            neg_t_emb = entity_emb[neg_t]
            
            # Compute scores
            pos_scores = self.link_predictor(pos_h_emb, pos_r, pos_t_emb)
            neg_scores = self.link_predictor(neg_h_emb, neg_r, neg_t_emb)
            
            # Link prediction loss
            target = torch.ones_like(pos_scores)
            link_loss = self.link_criterion(pos_scores, neg_scores, target)
            
            # === Relation Learning Training ===
            # Create relation prediction dataset
            h_entities = torch.tensor(batch_triples[:, 0], device=self.device)
            t_entities = torch.tensor(batch_triples[:, 2], device=self.device)
            true_relations = torch.tensor(batch_triples[:, 1], device=self.device)
            
            # Get embeddings
            h_emb = entity_emb[h_entities]
            t_emb = entity_emb[t_entities]
            
            # Predict relations
            relation_logits = self.relation_predictor(h_emb, t_emb)
            
            # Relation learning loss
            relation_loss = self.relation_criterion(relation_logits, true_relations)
            
            # Combined loss
            total_loss = link_loss + self.args.relation_loss_weight * relation_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            link_loss_total += link_loss.item()
            relation_loss_total += relation_loss.item()
            num_batches += 1
        
        avg_link_loss = link_loss_total / num_batches
        avg_relation_loss = relation_loss_total / num_batches
        avg_total_loss = avg_link_loss + self.args.relation_loss_weight * avg_relation_loss
        
        return avg_link_loss, avg_relation_loss, avg_total_loss
    
    def validate(self, epoch):
        """Validate the model on both tasks.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Tuple of (link_mrr, relation_accuracy)
        """
        print("Evaluating on validation set...")
        
        # Link prediction validation
        link_mrr, link_hits = evaluate_filtered(
            self.model, self.link_predictor, self.g, self.valid_triples, 
            self.all_triples, self.entity2id, self.rel2id, self.device,
            self.args.hits_k
        )
        
        print(f"Link Prediction - Validation MRR: {link_mrr:.4f}")
        for k, v in link_hits.items():
            print(f"Link Prediction - Validation Hits@{k}: {v:.4f}")
        
        # Relation prediction validation
        relation_results = evaluate_relation_prediction(
            self.model, self.relation_predictor, self.g, self.valid_triples,
            self.entity2id, self.rel2id, self.device, num_samples=100
        )
        
        relation_accuracy = relation_results['accuracy']
        print(f"Relation Prediction - Validation Accuracy: {relation_accuracy:.4f}")
        
        return link_mrr, relation_accuracy
    
    def save_best_checkpoint(self, epoch, link_mrr, relation_accuracy):
        """Save best checkpoint based on combined score.
        
        Args:
            epoch: Current epoch number
            link_mrr: Link prediction MRR
            relation_accuracy: Relation prediction accuracy
        """
        # Combined score (you can adjust weights)
        combined_score = link_mrr + 0.5 * relation_accuracy
        
        if combined_score > self.best_val_mrr:
            self.best_val_mrr = combined_score
            self.best_epoch = epoch
            
            save_checkpoint(
                self.model, self.link_predictor, self.optimizer, epoch, combined_score,
                self.checkpoint_path,
                relation_predictor_state_dict=self.relation_predictor.state_dict(),
                link_mrr=link_mrr,
                relation_accuracy=relation_accuracy
            )
            print(f"Best checkpoint saved at epoch {epoch}")
    
    def train(self):
        """Main training loop for joint training.
        
        Returns:
            Tuple of (test_link_mrr, test_relation_accuracy)
        """
        print(f"Starting joint training for {self.args.n_epochs} epochs...")
        print(f"Batch size: {self.args.batch_size}, Learning rate: {self.args.lr}")
        print(f"Hidden dim: {self.args.h_dim}, Bases: {self.args.n_bases}")
        print(f"Layers: {self.args.n_layers}, Dropout: {self.args.dropout}")
        print(f"Relation loss weight: {self.args.relation_loss_weight}")
        
        start_time = time.time()
        
        for epoch in range(self.args.n_epochs):
            epoch_start = time.time()
            
            # Training
            link_loss, relation_loss, total_loss = self.train_epoch(epoch)
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch {epoch:03d} | Link Loss: {link_loss:.4f} | Relation Loss: {relation_loss:.4f} | Total Loss: {total_loss:.4f} | Time: {format_time(epoch_time)}")
            
            # Validation every eval_interval epochs
            if (epoch + 1) % self.args.eval_interval == 0:
                link_mrr, relation_accuracy = self.validate(epoch)
                self.save_best_checkpoint(epoch, link_mrr, relation_accuracy)
        
        total_time = time.time() - start_time
        print(f"\nJoint training completed in {format_time(total_time)}")
        print(f"Best combined score: {self.best_val_mrr:.4f} at epoch {self.best_epoch}")
        
        # Load best checkpoint and evaluate on test set
        return self.evaluate_best_model()
    
    def evaluate_best_model(self):
        """Load best checkpoint and evaluate on test set.
        
        Returns:
            Tuple of (test_link_mrr, test_relation_accuracy)
        """
        print("Loading best checkpoint and evaluating on test set...")
        
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.link_predictor.load_state_dict(checkpoint['predictor_state_dict'])
        self.relation_predictor.load_state_dict(checkpoint['relation_predictor_state_dict'])
        
        # Link prediction evaluation
        test_link_mrr, test_link_hits = evaluate_filtered(
            self.model, self.link_predictor, self.g, self.test_triples, 
            self.all_triples, self.entity2id, self.rel2id, self.device,
            self.args.hits_k
        )
        
        print_evaluation_results(test_link_mrr, test_link_hits, "Link Prediction Test")
        
        # Relation prediction evaluation
        test_relation_results = evaluate_relation_prediction(
            self.model, self.relation_predictor, self.g, self.test_triples,
            self.entity2id, self.rel2id, self.device
        )
        
        print_relation_prediction_results(test_relation_results)
        
        return test_link_mrr, test_relation_results['accuracy']


class LinkPredictionTrainer:
    """Trainer class for link prediction only (original functionality)."""
    
    def __init__(self, model, predictor, g, train_triples, valid_triples, test_triples,
                 all_triples, entity2id, rel2id, device, args):
        """Initialize link prediction trainer.
        
        Args:
            model: RGCN model
            predictor: DistMult predictor
            g: DGL graph
            train_triples: Training triples
            valid_triples: Validation triples
            test_triples: Test triples
            all_triples: All triples for filtering
            entity2id: Entity to ID mapping
            rel2id: Relation to ID mapping
            device: Device to train on
            args: Training arguments
        """
        self.model = model
        self.predictor = predictor
        self.g = g
        self.train_triples = train_triples
        self.valid_triples = valid_triples
        self.test_triples = test_triples
        self.all_triples = all_triples
        self.entity2id = entity2id
        self.rel2id = rel2id
        self.device = device
        self.args = args
        
        # Training components
        self.optimizer = optim.Adam(
            list(model.parameters()) + list(predictor.parameters()),
            lr=args.lr, weight_decay=args.weight_decay
        )
        self.criterion = nn.MarginRankingLoss(margin=args.margin)
        
        # Training state
        self.best_val_mrr = 0.0
        self.best_epoch = -1
        self.checkpoint_path = f'{args.checkpoint_dir}/best_dgl_rgcn_umls.pt'
        
        # Create checkpoint directory
        import os
        os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        self.predictor.train()
        
        # Shuffle training triples
        train_indices = np.random.permutation(len(self.train_triples))
        epoch_loss = 0.0
        num_batches = 0
        
        # Training batches
        for i in range(0, len(train_indices), self.args.batch_size):
            batch_indices = train_indices[i:i + self.args.batch_size]
            batch_triples = self.train_triples[batch_indices]
            
            # Generate negative samples
            neg_triples = negative_sampling(
                batch_triples, len(self.entity2id), self.args.num_neg
            )
            
            # Get embeddings
            entity_emb = self.model()
            
            # Positive triples
            pos_h = torch.tensor(batch_triples[:, 0], device=self.device)
            pos_r = torch.tensor(batch_triples[:, 1], device=self.device)
            pos_t = torch.tensor(batch_triples[:, 2], device=self.device)
            
            # Negative triples
            neg_h = torch.tensor(neg_triples[:, 0], device=self.device)
            neg_r = torch.tensor(neg_triples[:, 1], device=self.device)
            neg_t = torch.tensor(neg_triples[:, 2], device=self.device)
            
            # Get embeddings
            pos_h_emb = entity_emb[pos_h]
            pos_t_emb = entity_emb[pos_t]
            neg_h_emb = entity_emb[neg_h]
            neg_t_emb = entity_emb[neg_t]
            
            # Compute scores
            pos_scores = self.predictor(pos_h_emb, pos_r, pos_t_emb)
            neg_scores = self.predictor(neg_h_emb, neg_r, neg_t_emb)
            
            # Loss
            target = torch.ones_like(pos_scores)
            loss = self.criterion(pos_scores, neg_scores, target)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        return avg_loss
    
    def validate(self, epoch):
        """Validate the model.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Validation MRR
        """
        print("Evaluating on validation set...")
        val_mrr, val_hits = evaluate_filtered(
            self.model, self.predictor, self.g, self.valid_triples, 
            self.all_triples, self.entity2id, self.rel2id, self.device,
            self.args.hits_k
        )
        
        print(f"Validation MRR: {val_mrr:.4f}")
        for k, v in val_hits.items():
            print(f"Validation Hits@{k}: {v:.4f}")
        
        return val_mrr
    
    def save_best_checkpoint(self, epoch, val_mrr):
        """Save best checkpoint based on validation MRR.
        
        Args:
            epoch: Current epoch number
            val_mrr: Validation MRR
        """
        if val_mrr > self.best_val_mrr:
            self.best_val_mrr = val_mrr
            self.best_epoch = epoch
            
            save_checkpoint(
                self.model, self.predictor, self.optimizer, epoch, val_mrr,
                self.checkpoint_path
            )
            print(f"Best checkpoint saved at epoch {epoch}")
    
    def train(self):
        """Main training loop.
        
        Returns:
            Tuple of (test_mrr, test_hits)
        """
        print(f"Starting training for {self.args.n_epochs} epochs...")
        print(f"Batch size: {self.args.batch_size}, Learning rate: {self.args.lr}")
        print(f"Hidden dim: {self.args.h_dim}, Bases: {self.args.n_bases}")
        print(f"Layers: {self.args.n_layers}, Dropout: {self.args.dropout}")
        
        start_time = time.time()
        
        for epoch in range(self.args.n_epochs):
            epoch_start = time.time()
            
            # Training
            avg_loss = self.train_epoch(epoch)
            epoch_time = time.time() - epoch_start
            
            print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Time: {format_time(epoch_time)}")
            
            # Validation every eval_interval epochs
            if (epoch + 1) % self.args.eval_interval == 0:
                val_mrr = self.validate(epoch)
                self.save_best_checkpoint(epoch, val_mrr)
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {format_time(total_time)}")
        print(f"Best validation MRR: {self.best_val_mrr:.4f} at epoch {self.best_epoch}")
        
        # Load best checkpoint and evaluate on test set
        return self.evaluate_best_model()
    
    def evaluate_best_model(self):
        """Load best checkpoint and evaluate on test set.
        
        Returns:
            Tuple of (test_mrr, test_hits)
        """
        print("Loading best checkpoint and evaluating on test set...")
        
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.predictor.load_state_dict(checkpoint['predictor_state_dict'])
        
        test_mrr, test_hits = evaluate_filtered(
            self.model, self.predictor, self.g, self.test_triples, 
            self.all_triples, self.entity2id, self.rel2id, self.device,
            self.args.hits_k
        )
        
        print_evaluation_results(test_mrr, test_hits, "Test")
        
        return test_mrr, test_hits


class RelationLearningTrainer:
    """Trainer for relation learning only."""
    
    def __init__(self, model, relation_predictor, g, train_triples, valid_triples, test_triples,
                 all_triples, entity2id, rel2id, device, args):
        self.model = model
        self.relation_predictor = relation_predictor
        self.g = g
        self.train_triples = train_triples
        self.valid_triples = valid_triples
        self.test_triples = test_triples
        self.all_triples = all_triples
        self.entity2id = entity2id
        self.rel2id = rel2id
        self.device = device
        self.args = args
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.relation_predictor.parameters()),
            lr=args.lr, weight_decay=args.weight_decay
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Best metrics
        self.best_accuracy = 0.0
        self.best_epoch = 0
        
        # Create directories
        import os
        def create_directories(paths):
            for path in paths:
                if not os.path.exists(path):
                    os.makedirs(path)
                    print(f"Created directory: {path}")
        create_directories([args.checkpoint_dir, args.log_dir])
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        self.relation_predictor.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Simple approach: use all training triples
        batch_size = self.args.batch_size
        num_triples = len(self.train_triples)
        
        for i in range(0, num_triples, batch_size):
            batch_triples = self.train_triples[i:i + batch_size]
            
            if len(batch_triples) == 0:
                continue
            
            # Extract head, relation, tail
            heads = torch.tensor(batch_triples[:, 0], device=self.device)
            relations = torch.tensor(batch_triples[:, 1], device=self.device)
            tails = torch.tensor(batch_triples[:, 2], device=self.device)
            
            # Get entity embeddings
            entity_emb = self.model()
            
            # Get head and tail embeddings
            head_emb = entity_emb[heads]
            tail_emb = entity_emb[tails]
            
            # Forward pass
            logits = self.relation_predictor(head_emb, tail_emb)
            loss = self.criterion(logits, relations)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def validate(self, epoch):
        """Validate the model."""
        self.model.eval()
        self.relation_predictor.eval()
        
        with torch.no_grad():
            # Evaluate on validation set
            from evaluate import evaluate_relation_prediction
            results = evaluate_relation_prediction(
                self.model, self.relation_predictor, self.g, self.valid_triples,
                self.entity2id, self.rel2id, self.device, num_samples=100
            )
            
            accuracy = results['accuracy']
            
            print(f"Relation Learning - Validation Accuracy: {accuracy:.4f}")
            
            return accuracy
    
    def save_best_checkpoint(self, epoch, accuracy):
        """Save best checkpoint."""
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_epoch = epoch
            
            checkpoint_path = f'{self.args.checkpoint_dir}/best_relation_learning_rgcn_umls.pt'
            save_checkpoint(
                self.model, self.relation_predictor, self.optimizer, epoch,
                accuracy, checkpoint_path, val_accuracy=accuracy
            )
            print(f"Checkpoint saved to {checkpoint_path}")
            print(f"Best checkpoint saved at epoch {epoch}")
    
    def train(self, num_epochs):
        """Train the model."""
        print(f"Starting relation learning training for {num_epochs} epochs...")
        print(f"Batch size: {self.args.batch_size}, Learning rate: {self.args.lr}")
        print(f"Hidden dim: {self.args.h_dim}, Bases: {self.args.n_bases}")
        print(f"Layers: {self.args.n_layers}, Dropout: {self.args.dropout}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            # Training
            train_loss = self.train_epoch(epoch)
            
            # Validation
            if epoch % self.args.eval_interval == 0:
                val_accuracy = self.validate(epoch)
                self.save_best_checkpoint(epoch, val_accuracy)
            
            # Print progress
            if epoch % 10 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch:03d} | Loss: {train_loss:.4f}")
        
        training_time = time.time() - start_time
        
        print(f"\nRelation learning training completed in {time.strftime('%H:%M:%S', time.gmtime(training_time))}")
        print(f"Best validation accuracy: {self.best_accuracy:.4f} at epoch {self.best_epoch}")
        
        return self.best_accuracy
    
    def evaluate_best_model(self):
        """Evaluate the best model on test set."""
        print("Loading best checkpoint and evaluating on test set...")
        
        checkpoint_path = f'{self.args.checkpoint_dir}/best_relation_learning_rgcn_umls.pt'
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.relation_predictor.load_state_dict(checkpoint['predictor_state_dict'])
            print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")
        
        # Evaluate on test set
        from evaluate import evaluate_relation_prediction
        test_results = evaluate_relation_prediction(
            self.model, self.relation_predictor, self.g, self.test_triples,
            self.entity2id, self.rel2id, self.device
        )
        
        print("\n=== Relation Learning Test Results ===")
        print(f"Accuracy: {test_results['accuracy']:.4f}")
        print(f"Precision: {test_results['precision']:.4f}")
        print(f"Recall: {test_results['recall']:.4f}")
        print(f"F1 Score: {test_results['f1_score']:.4f}")
        if 'confidence' in test_results:
            print(f"Confidence: {test_results['confidence']:.4f} ± {test_results['confidence_std']:.4f}")
        
        return test_results


def train_model(model, predictor, g, train_triples, valid_triples, test_triples,
                all_triples, entity2id, rel2id, device, args):
    """Convenience function to train a model (link prediction only).
    
    Args:
        model: RGCN model
        predictor: DistMult predictor
        g: DGL graph
        train_triples: Training triples
        valid_triples: Validation triples
        test_triples: Test triples
        all_triples: All triples for filtering
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to train on
        args: Training arguments
        
    Returns:
        Tuple of (test_mrr, test_hits)
    """
    trainer = LinkPredictionTrainer(
        model, predictor, g, train_triples, valid_triples, test_triples,
        all_triples, entity2id, rel2id, device, args
    )
    
    return trainer.train()


def train_joint_model(model, link_predictor, relation_predictor, g, train_triples, valid_triples, test_triples,
                     all_triples, entity2id, rel2id, device, args):
    """Convenience function to train a joint model.
    
    Args:
        model: RGCN model
        link_predictor: DistMult predictor for link prediction
        relation_predictor: Relation predictor for relation learning
        g: DGL graph
        train_triples: Training triples
        valid_triples: Validation triples
        test_triples: Test triples
        all_triples: All triples for filtering
        entity2id: Entity to ID mapping
        rel2id: Relation to ID mapping
        device: Device to train on
        args: Training arguments
        
    Returns:
        Tuple of (test_link_mrr, test_relation_accuracy)
    """
    trainer = JointTrainer(
        model, link_predictor, relation_predictor, g, train_triples, valid_triples, test_triples,
        all_triples, entity2id, rel2id, device, args
    )
    
    return trainer.train()


def train_relation_learning_only(model, relation_predictor, g, train_triples, valid_triples, test_triples,
                                all_triples, entity2id, rel2id, device, args):
    """Train relation learning only."""
    trainer = RelationLearningTrainer(
        model, relation_predictor, g, train_triples, valid_triples, test_triples,
        all_triples, entity2id, rel2id, device, args
    )
    
    # Train the model
    best_accuracy = trainer.train(args.n_epochs)
    
    # Evaluate best model
    test_results = trainer.evaluate_best_model()
    
    return test_results
