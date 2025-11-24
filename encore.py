from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.covariance import EmpiricalCovariance

from numpy.linalg import norm, pinv
from .base_postprocessor import BasePostprocessor

import torch.nn.functional as F

import random

import time

class IncrementalPCATorch:
    """
    Pure PyTorch implementation of Incremental PCA for GPU computation.
    """
    
    def __init__(self, n_components=256, device='cuda'):
        self.n_components = n_components
        self.device = device
        
        # Initialize variables
        self.mean_ = None
        self.components_ = None
        self.singular_values_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        
        # For incremental updates
        self.n_samples_seen_ = 0
        self.n_features_ = None
        
    def _update_mean_and_components(self, X):
        """
        Update mean and components incrementally using Gram-Schmidt process.
        """
        batch_size = X.shape[0]
        
        if self.mean_ is None:
            # First batch
            self.mean_ = X.mean(dim=0, keepdim=True)
            self.n_features_ = X.shape[1]
            self.n_samples_seen_ = batch_size
            
            # Center the data
            X_centered = X - self.mean_
            
            # Compute SVD for initial components
            U, S, V = torch.svd(X_centered.T @ X_centered / (batch_size - 1))
            
            # Take first n_components
            self.components_ = V[:, :self.n_components].T #
            self.singular_values_ = S#[:self.n_components]
            self.explained_variance_ = S#[:self.n_components]
            
        else:
            # Update mean incrementally
            total_samples = self.n_samples_seen_ + batch_size
            new_mean = (self.n_samples_seen_ * self.mean_ + X.sum(dim=0, keepdim=True)) / total_samples
            
            # Center current batch with updated mean
            X_centered = X - new_mean
            
            # Center previous data conceptually (for covariance update)
            prev_centered_contribution = self.n_samples_seen_ * (self.mean_ - new_mean)
            
            # Compute incremental covariance matrix update
            # This is a simplified approach - for production, consider more numerically stable methods
            batch_cov = X_centered.T @ X_centered
            prev_cov_adjustment = torch.outer(prev_centered_contribution.squeeze(), prev_centered_contribution.squeeze())
            
            # Combine covariances
            total_cov = (self.explained_variance_.diag() * (self.n_samples_seen_ - 1) + 
                        batch_cov + prev_cov_adjustment) / (total_samples - 1)
            
            # Update components via eigendecomposition
            eigenvals, eigenvecs = torch.linalg.eigh(total_cov, UPLO='U')
            
            # Sort in descending order
            idx = torch.argsort(eigenvals, descending=True)
            eigenvals = eigenvals[idx]
            eigenvecs = eigenvecs[:, idx]
            
            # Update components
            self.components_ = eigenvecs[:, :self.n_components].T #[:, :self.n_components]
            self.singular_values_ = eigenvals#[:self.n_components]
            self.explained_variance_ = eigenvals#[:self.n_components]
            
            # Update mean and sample count
            self.mean_ = new_mean
            self.n_samples_seen_ = total_samples
    
    def partial_fit(self, X):
        """
        Incrementally fit the PCA model with a batch of data.
        
        Args:
            X: Input tensor of shape [batch_size, n_features]
        """
        X = X.to(self.device)
        self._update_mean_and_components(X)
        return self
    
    def transform(self, X):
        """
        Transform data using learned PCA components.
        
        Args:
            X: Input tensor of shape [batch_size, n_features]
            
        Returns:
            Transformed tensor of shape [batch_size, n_components]
        """
        if self.components_ is None:
            raise ValueError("PCA must be fitted before transform")
            
        X = X.to(self.device)
        X_centered = X - self.mean_
        return X_centered @ self.components_.T
    
    def explained_variance_ratio(self):
        self.explained_variance_ratio_ = self.explained_variance_[:self.n_components].pow(2).sum() / self.explained_variance_.pow(2).sum()


class GspacePostprocessor(BasePostprocessor):
   

    def __init__(self, config):
        """
        Initialize the GspacePostprocessor.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.setup_flag = False
        self.device='cuda'
        self.samples_per_class = 10
        self.n_components = 308  # PCA components 734 for VisionTransformers/ConvNext, 486 for resnet18_32x32

        self.device = torch.device("cuda")
        
        # Variables to store global mean feature, class-wise mean features, and corresponding logits
        self.global_mean_feature = None
        self.classwise_mean_features = {}
        self.mean_logits = None
        self.class_similarity = None
        
        # Initialize incremental PCA
        self.incremental_pca = IncrementalPCATorch(n_components=self.n_components, device=self.device)

        # self.mean_maxlogit = 0
        # self.num_samples = 0

    
    @torch.no_grad()
    def setup(self, model, train_loader, OOD_loader):
        """
        Compute the global mean feature and class-wise mean features across all training samples and obtain
        corresponding logits using normalized dot product with classifier weights.
        
        Args:
            model: The neural network model
            train_loader: DataLoader for training data
            OOD_loader: Not used in current implementation
        """
        model.eval()
        
        # Process features batch by batch for incremental PCA
        all_features_for_mean = None
        num_samples_for_mean = 0
        
        print("Computing incremental PCA...")
        with torch.no_grad():
            for batch in tqdm(train_loader["train"], desc="Processing batches for PCA"):
                inputs, targets = batch['data'].to(self.device), batch['label'].to(self.device)
                
                # Get features
                logits, features = model(inputs, return_feature=True)
                # self.mean_maxlogit += logits.max(1)[0].sum()
                # self.num_samples += len(targets)
                # print("Shape of the features:", features.size())

            #    raise Exception

                
                # Collect for global mean computation
                if all_features_for_mean is not None:
                    all_features_for_mean = all_features_for_mean + features.sum(0)
                    num_samples_for_mean += len(features)
                else:
                    all_features_for_mean = features.sum(0)
                    num_samples_for_mean += len(features)

                # Update incremental PCA with current batch
                self.incremental_pca.partial_fit(features)
        
        # Compute global mean feature across all training samples
        # all_features = torch.cat(all_features_for_mean, dim=0)
        self.mean_features = all_features_for_mean / num_samples_for_mean #.mean(0, keepdim=True)
        
        # Get PCA projection matrix (components)
        self.pca_projection_mat = self.incremental_pca.components_.T  # [feature_dim, n_components]
        self.incremental_pca.explained_variance_ratio()
        
        print(f"PCA setup complete. Components shape: {self.pca_projection_mat.shape}")
        print(f"Explained variance ratio: {self.incremental_pca.explained_variance_ratio_ if hasattr(self.incremental_pca, 'explained_variance_ratio_') else 'Not computed'}")

        # self.mean_maxlogit = self.mean_maxlogit / self.num_samples
        # print(f"Mean max logit value: {self.mean_maxlogit}")
    def postprocess(self, model, data_batch):
        """
        Compute OOD scores using energy scores with mean logit subtraction.
        Logits are computed using normalized dot product between features and classifier weights.
        
        Args:
            model: The neural network model
            data_batch: Batch of data (inputs)
        Returns:
            predicted_classes: Predicted class labels
            ood_scores: Energy scores as OOD scores
        """
        # start = time.time()

        model.eval()
        inputs = data_batch
        inputs = inputs.to(self.device)
        
        # Get features
        with torch.no_grad():
            orig_logits, features = model(inputs, return_feature=True)
        
        # Get classifier layer
        fc_layer = model.get_fc_layer()
        classifier_weights = fc_layer.weight  # [num_classes, feature_dim]
        # classifier_bias = fc_layer.bias if fc_layer.bias is not None else None

        # Project features using incremental PCA
        projected_features = self.incremental_pca.transform(features)
        projected_feature_norm = projected_features.norm(2, dim=1)
        orig_feature_norm = features.norm(2, dim=1)
        scaling_vector = (0 * projected_feature_norm / orig_feature_norm).exp() #orig_logits.max(1)[0] or fixed value, ususally 3 works best

        scaling_vector = scaling_vector.view(-1, 1)
  
        # Normalize features and classifier weights
        normalized_features =  scaling_vector * F.normalize(features, p=2, dim=1)  # [batch_size, feature_dim] 
        # normalized_weights = F.normalize(classifier_weights, p=2, dim=1)  # [num_classes, feature_dim]
        normalized_weights = classifier_weights
        # normalized_weights = normalized_weights - normalized_weights.mean(0).view(1, -1)
        
        # Compute logits as dot product between normalized vectors
        logits = torch.matmul(normalized_features, normalized_weights.T) # [batch_size, num_classes]
        # logits = logits + classifier_bias
        
        # Get predicted classes from logits
        predicted_classes = orig_logits.argmax(1)
        
        # Use modified logits for OOD scoring
        # modified_logits = logits
        
        # Compute energy scores using logsumexp
        ood_scores = torch.logsumexp(logits, dim=1)

        # end = time.time()

        # print("Required time:", end - start)

        # raise Exception
        
        return predicted_classes.detach().cpu(), ood_scores.detach().cpu()
    
    def set_hyperparam(self, hyperparam: list) -> None:
        """
        Set hyperparameters for the postprocessor.
        
        Args:
            hyperparam: List of hyperparameters
        """
        self.dim = hyperparam[0]
        
    def get_hyperparam(self) -> int:
        """
        Get current hyperparameter value.
        
        Returns:
            Current dimension hyperparameter
        """
        return self.dim