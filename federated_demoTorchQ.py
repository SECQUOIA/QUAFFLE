#!/usr/bin/env python3
import os
import argparse
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import flwr as fl
from flwr.common import Parameters, FitRes, EvaluateRes, parameters_to_ndarrays, ndarrays_to_parameters
from flwr.server.strategy import FedAvg
import torch
import torch.nn as nn

from utilsTorch import QVUNetSegmentation, FloodSegmentationDataset, get_dataloaders, segmentation_loss, fedprox_proximal_loss, train_one_epoch, evaluate_model, save_training_curves, visualize_results
from torch.utils.data import DataLoader, Subset
import copy
from results_tracker import save_results_to_excel
from tools.provenance import collect_provenance, format_provenance, print_provenance
from tools import training_common as tc

def parse_args():
    parser = argparse.ArgumentParser(description="Federated Quantum Flood Segmentation")
    parser.add_argument('--partition', choices=list(tc.PARTITION_CHOICES), default='random',
                        help='Data partitioning strategy (default: random)')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Dirichlet concentration parameter, lower = more non-IID (default: 0.5)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--dataset', choices=['optical', 'sar', 'combined'], default='optical',
                        help='Dataset to use (default: optical)')
    tc.add_common_args(parser, quantum=True, federated=True)
    return parser.parse_args()


def split_dataset_among_clients(dataset, num_clients, seed=42):
    """Legacy random IID split (unused). main() uses tc.build_federated_split,
    which carves a global validation set first."""
    import random
    random.seed(seed)
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    client_datasets = []
    samples_per_client = len(dataset) // num_clients
    for i in range(num_clients):
        start_idx = i * samples_per_client
        end_idx = start_idx + samples_per_client if i < num_clients - 1 else len(dataset)
        client_datasets.append(Subset(dataset, indices[start_idx:end_idx]))
    return client_datasets


def get_flood_labels(dataset):
    """Label each sample: 1=flood-dominant (flood ratio > 5%), 0=non-flood."""
    print("Computing per-sample flood labels for Dirichlet partitioning...")
    labels = []
    for i in range(len(dataset)):
        _, mask = dataset[i]
        labels.append(1 if mask.mean().item() > 0.05 else 0)
    return np.array(labels)


def split_dataset_dirichlet(dataset, num_clients, alpha, seed=42):
    """Legacy label-skew Dirichlet split without a size guard (unused).
    main() uses tc.build_federated_split."""
    rng = np.random.default_rng(seed)
    labels = get_flood_labels(dataset)
    classes = np.unique(labels)
    client_indices = [[] for _ in range(num_clients)]
    for c in classes:
        class_idx = np.where(labels == c)[0]
        rng.shuffle(class_idx)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        splits = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        for cid, chunk in enumerate(np.split(class_idx, splits)):
            client_indices[cid].extend(chunk.tolist())
    sizes = [len(idxs) for idxs in client_indices]
    print(f"Dirichlet (alpha={alpha}) client sizes: {sizes}")
    return [Subset(dataset, idxs) for idxs in client_indices]

def torch_params_to_numpy(model) -> List[np.ndarray]:
    """Convert PyTorch model parameters to numpy arrays."""
    return [param.detach().cpu().numpy() for param in model.parameters()]

def numpy_to_torch_params(model, numpy_params: List[np.ndarray]):
    """Load numpy arrays into PyTorch model parameters atomically."""
    model_params = list(model.parameters())
    if len(model_params) != len(numpy_params):
        raise ValueError(
            f"Parameter count mismatch: model expects {len(model_params)} tensors, "
            f"received {len(numpy_params)}"
        )
    validated = []
    for idx, (param, numpy_param) in enumerate(zip(model_params, numpy_params)):
        arr = np.asarray(numpy_param)
        if tuple(param.shape) != tuple(arr.shape):
            raise ValueError(
                f"Parameter shape mismatch at index {idx}: model expects {tuple(param.shape)}, "
                f"received {tuple(arr.shape)}"
            )
        validated.append(arr)
    for param, arr in zip(model_params, validated):
        param.data = torch.from_numpy(arr).to(param.device)

def get_config():
    """Get configuration for federated quantum flood segmentation."""
    config = {
        'image_size': 128,
        'base_channels': 32,  # Main dimension parameter for QVUNet
        'init_dim': 32,       # Initial dimension (can be different from base_channels)
        'out_dim': 2,         # Output channels for binary segmentation
        'dim_mults': (1, 2, 4, 8),  # Dimension multipliers for each resolution level
        'resnet_block_groups': 4,   # Number of groups for group normalization
        'quantum_channels': 32,     # Number of channels processed by quantum circuits
        'batch_size': 8,
        'learning_rate': 1e-4,
        'seed': 42,
        'quantum_backend': 'pennylane',  # pennylane or ptlayer
        
        # Federated Learning specific
        'num_clients': 4,
        'local_epochs': 4,
        'fed_rounds': 25,  # Total federated rounds
        'clients_per_round': 4,  # Number of clients participating per round
        'fraction_evaluate': 1, 
        'log_every': 5,  # Log every N federated rounds
        'eval_every': 5,  # Evaluate every N federated rounds
        
        # Results saving settings
        'save_samples': True,
        'num_train_samples': 6,
        'num_val_samples': 6,
        'num_test_samples': 20,
    }
    return config

class QuantumFlowerClient(fl.client.NumPyClient):
    """Flower client for quantum model training."""
    
    def __init__(self, client_id: int, client_dataset: Subset, config: Dict, device_str: str):

        import torch
        
        self.client_id = client_id
        self.client_dataset = client_dataset
        self.config = config
        
        # Set seeds for this client to ensure reproducibility
        client_seed = config['seed'] + client_id  # Different seed for each client
        torch.manual_seed(client_seed)
        torch.cuda.manual_seed(client_seed)
        torch.cuda.manual_seed_all(client_seed)
        np.random.seed(client_seed)
        
        # Check if GPU is available in this worker process
        self.device = torch.device(device_str)
        if self.device.type == 'cuda' and torch.cuda.is_available():
            pass  # Use GPU
        else:
            self.device = torch.device('cpu')
            print(f"Client {client_id}: GPU not available, using CPU")
            
        self.template_model = None
        self.local_model = None
        
        # Create data loader for this client with reproducible shuffling
        # Shuffle order is re-seeded every round in fit() from
        # (seed, client_id, server_round). Flower rebuilds clients each round,
        # so a loader seeded only from (seed, client_id) replayed the same
        # batch order in every round.
        self.client_loader = tc.make_loader(
            client_dataset, config['batch_size'], True,
            tc.client_round_seed(config['seed'], client_id, 0))
        self.eval_loader = tc.make_loader(
            tc.unwrap_dataset(client_dataset), config['batch_size'], False, config['seed'])
    
        print(f"Client {client_id} initialized with {len(client_dataset)} samples on {self.device}")
    
    def get_parameters(self, config: Dict[str, fl.common.Scalar]) -> List[np.ndarray]:
        """Return model parameters as numpy arrays."""
        import torch
        
        model_to_use = self.local_model if self.local_model is not None else self.template_model
        params = torch_params_to_numpy(model_to_use)
        return params
    
    def fit(self, parameters: List[np.ndarray], config: Dict[str, fl.common.Scalar]) -> Tuple[List[np.ndarray], int, Dict]:
        """Train model locally and return updated parameters."""
        import torch
        
        print(f"Client {self.client_id} starting local training...")
        
        # Set seeds and CudnnModule settings for this training session
        training_seed = tc.seed_client_round(self.config['seed'], self.client_id, config)
        self.client_loader = tc.make_loader(
            self.client_dataset, self.config['batch_size'], True, training_seed)
        
        if self.template_model is None:
            self.template_model = tc.build_model(QVUNetSegmentation, self.config)
            self.template_model.to(self.device)

        # Reuse template_model as local_model — no deep copy.
        # Deep-copying would double GPU memory per actor, which OOMs for
        # higher quantum_channels values. Loading incoming parameters
        # directly into the single model is equivalent behavior.
        self.local_model = self.template_model

        # Update parameters if provided
        if parameters:
            numpy_to_torch_params(self.local_model, parameters)

        fedprox_mu = tc.effective_fedprox_mu(self.config)
        global_params = (
            [p.detach().clone() for p in self.local_model.parameters()]
            if fedprox_mu > 0.0
            else None
        )
        
        # Create optimizer for local training
        optimizer = torch.optim.Adam(
            self.local_model.parameters(), 
            lr=self.config['learning_rate']
        )
        
        # Local training for specified epochs
        self.local_model.train()
        
        total_loss = 0.0
        total_acc = 0.0
        total_batches = 0
        
        for epoch in range(self.config['local_epochs']):
            epoch_loss = 0.0
            epoch_acc = 0.0
            epoch_batches = 0
            
            for batch_idx, (images, masks) in enumerate(self.client_loader):
                images, masks = images.to(self.device), masks.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                # Create dummy time steps for the model
                B = images.shape[0]
                dummy_time = torch.zeros((B,), dtype=torch.float32, device=self.device)
                logits = self.local_model.model(images, dummy_time)
                
                # Compute loss
                masks_long = masks.squeeze(1).long()
                loss = segmentation_loss(
                    logits, masks_long, loss_mode=self.config.get('loss', 'ce')
                )
                if fedprox_mu > 0.0 and global_params is not None:
                    loss = loss + fedprox_proximal_loss(self.local_model, global_params, fedprox_mu)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                # Compute accuracy
                preds = torch.argmax(logits, dim=1)
                correct = (preds == masks_long).sum().item()
                total_pixels = np.prod(preds.shape)
                accuracy = correct / total_pixels
                
                epoch_loss += loss.item()
                epoch_acc += accuracy
                epoch_batches += 1
            
            avg_epoch_loss = epoch_loss / epoch_batches if epoch_batches > 0 else 0.0
            avg_epoch_acc = epoch_acc / epoch_batches if epoch_batches > 0 else 0.0
            
            total_loss += avg_epoch_loss
            total_acc += avg_epoch_acc
            total_batches += 1
        
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        avg_acc = total_acc / total_batches if total_batches > 0 else 0.0
        
        print(f"Client {self.client_id} completed training: Loss={avg_loss:.4f}, Acc={avg_acc:.4f}")
        
        # Return updated parameters, number of examples, and metrics
        updated_params = torch_params_to_numpy(self.local_model)
        num_examples = len(self.client_dataset)
        metrics = {"loss": float(avg_loss), "accuracy": float(avg_acc)}
        
        return (updated_params, num_examples, metrics)
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, fl.common.Scalar]) -> Tuple[float, int, Dict]:
        """Evaluate model locally."""
        import torch

        if self.template_model is None:
            self.template_model = tc.build_model(QVUNetSegmentation, self.config)
            self.template_model.to(self.device)

        # Reuse template_model directly (no deep copy) to keep GPU memory
        # footprint to a single model per actor.
        if parameters:
            numpy_to_torch_params(self.template_model, parameters)

        # Evaluate on local data
        metrics = evaluate_model(self.template_model, self.eval_loader, self.device)
        
        loss = float(metrics['loss'])
        num_examples = len(self.client_dataset)
        eval_metrics = {
            "accuracy": float(metrics['accuracy']),
            "auc": float(metrics['auc'])
        }
        
        return (loss, num_examples, eval_metrics)

class QuantumFedAvg(tc.RoundOffsetMixin, FedAvg):
    """Custom FedAvg strategy with quantum model evaluation."""
    
    def __init__(self, val_loader, config, device_str, output_dir, **kwargs):
        super().__init__(**kwargs)
        self.val_loader = val_loader
        self.config = config
        self.template_model = None  # Will be created when needed
        self.device_str = device_str
        self.device = None  # Will be created when needed
        self.output_dir = output_dir
        self.round_metrics = []
        self.best_performance = 0.0
        self.select_metric = tc.select_metric_name(config)
        self.best_val_score = tc.initial_best_val_score(self.select_metric)
        self.best_round = None
        self.best_parameters = None
        self.best_val_metrics = None
        self.final_parameters = None
        self.final_round = None
        self.failed_rounds = []
        self._current_parameters = None
        self.fingerprint = None
        self.round_offset = 0
        self.resumed_from_round = 0
        
        # Create logs directory for evaluation scores
        self.logs_dir = os.path.join(output_dir, 'logs')
        os.makedirs(self.logs_dir, exist_ok=True)
        self.eval_log_path = os.path.join(self.logs_dir, 'evaluation_scores.txt')
    
    def aggregate_evaluate(self, server_round: int, results, failures):
        """Aggregate evaluation results and perform server-side evaluation."""
        import torch

        server_round += self.round_offset  # keep global numbering on resume
        # Call parent method
        aggregated_result = super().aggregate_evaluate(server_round, results, failures)
        
        # Server-side evaluation if we have validation data
        if self.val_loader is not None and len(results) > 0:
            # Get current global parameters
            if hasattr(self, '_current_parameters') and self._current_parameters is not None:
                if self.device is None:
                    self.device = torch.device(self.device_str)
                    if self.device.type == 'cuda' and not torch.cuda.is_available():
                        self.device = torch.device('cpu')
                
                if self.template_model is None:
                    self.template_model = tc.build_model(QVUNetSegmentation, self.config)
                    self.template_model.to(self.device)
                
                # Reuse template_model directly without redundant deepcopy (#10)
                eval_model = self.template_model
                numpy_params = tc.parameters_to_ndarrays_safe(self._current_parameters)
                numpy_to_torch_params(eval_model, numpy_params)
                
                # Evaluate global model
                metrics = evaluate_model(eval_model, self.val_loader, self.device)
                metrics['step'] = server_round
                
                # Track best validation checkpoint (#6)
                cand_score = tc.extract_val_score(metrics, self.select_metric)
                if self.best_parameters is None or tc.is_better_val_score(
                    cand_score, self.best_val_score, self.select_metric
                ):
                    self.best_val_score = cand_score
                    self.best_round = int(server_round)
                    self.best_val_metrics = dict(metrics)
                    self.best_parameters = tc.clone_flower_parameters(self._current_parameters)

                if metrics['auc'] > self.best_performance:
                    self.best_performance = metrics['auc']
                
                self.round_metrics.append(metrics)
                
                print(f"Global evaluation - Round {server_round}: "
                      f"Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, AUC={metrics['auc']:.4f}, IoU={metrics['iou']:.4f}, Dice={metrics['dice']:.4f}")

                # Log evaluation scores to text file
                with open(self.eval_log_path, 'a') as f:
                    f.write(f"Round {server_round}: Loss={metrics['loss']:.4f}, Accuracy={metrics['accuracy']:.4f}, AUC={metrics['auc']:.4f}, IoU={metrics['iou']:.4f}, Dice={metrics['dice']:.4f}\n")
                
                # Save unique checkpoint every 25 rounds
                if server_round % 25 == 0:
                    unique_checkpoint_path = os.path.join(self.output_dir, f'checkpoint_round_{server_round}.pt')
                    torch.save({
                        'model_state_dict': eval_model.state_dict(),
                        'round': server_round,
                        'round_metrics': self.round_metrics,
                        'best_performance': self.best_performance,
                        'best_val_score': self.best_val_score,
                        'best_round': self.best_round,
                    }, unique_checkpoint_path)
                    print(f"Unique checkpoint saved: checkpoint_round_{server_round}.pt")

        tc.fed_round_end(self, server_round)
        return aggregated_result
    
    def _ensure_param_spec(self):
        if getattr(self, '_param_spec', None) is not None:
            return self._param_spec
        if self.template_model is not None:
            self._param_spec = {name: tuple(p.shape) for name, p in self.template_model.named_parameters()}
        else:
            tmp = tc.build_model(QVUNetSegmentation, self.config)
            self._param_spec = {name: tuple(p.shape) for name, p in tmp.named_parameters()}
            del tmp
        self._param_keys = list(self._param_spec.keys())
        return self._param_spec

    def _ensure_param_keys(self):
        if getattr(self, '_param_keys', None) is not None:
            return self._param_keys
        return list(self._ensure_param_spec().keys())

    def aggregate_fit(self, server_round: int, results, failures):
        """Aggregate fit results and store parameters."""
        server_round += self.round_offset  # keep global numbering on resume
        if failures:
            # accept_failures=False makes FedAvg skip the round silently. Record
            # it so main() can mark the whole run as failed.
            self.failed_rounds.append((server_round, len(failures), repr(failures[0])[:500]))
            print(f"Round {server_round}: {len(failures)} client fit failures, first: {repr(failures[0])[:500]}")
        global_params = (
            getattr(self, '_round_start_parameters', None)
            or getattr(self, '_current_parameters', None)
            or getattr(self, 'initial_parameters', None)
        )
        results = tc.apply_comm_compression_to_fit_results(
            results, global_params, self.config
        )
        aggregated_result = super().aggregate_fit(server_round, results, failures)
        
        # Store current parameters for evaluation
        if aggregated_result is not None:
            agg_params, agg_metrics = aggregated_result
            if tc.effective_q_angle_agg(self.config) == 'circular':
                agg_params = tc.apply_circular_q_angle_agg_to_fit_result(
                    agg_params, results, self._ensure_param_spec(), self.config
                )
                aggregated_result = (agg_params, agg_metrics)
            self._current_parameters = aggregated_result[0]
            self.final_parameters = aggregated_result[0]
            self.final_round = int(server_round)
        
        return aggregated_result


CustomFedAvg = QuantumFedAvg

# Use the utility function for client dataset creation

def create_flower_client_fn(client_datasets: List[Subset], config: Dict, device_str: str):
    """Factory function to create Flower clients."""
    def client_fn(cid: str) -> QuantumFlowerClient:
        client_id = int(cid)
        client_dataset = client_datasets[client_id]
        return QuantumFlowerClient(client_id, client_dataset, config, device_str)
    
    return client_fn

def main():
    """Run federated quantum flood segmentation demo with Flower."""
    args = parse_args()

    _DATA_DIRS = {'optical': 'data/flood_optical', 'sar': 'data/flood_SAR', 'combined': 'data/flood_combined'}
    # Data paths
    (
        base_dir,
        train_images_dir,
        train_masks_dir,
        test_images_dir,
        test_masks_dir,
    ) = tc.resolve_data_dirs(args.dataset, getattr(args, 'data_root', None))
    print("=" * 60)
    print("Federated Quantum Flood Segmentation Demo with Flower")
    print("=" * 60)

    # Check data
    if not os.path.exists(train_images_dir):
        tc.fail_run(None, f"Training images not found: {train_images_dir}")

    config = get_config()
    config['seed'] = args.seed
    config['dataset'] = args.dataset
    if getattr(args, 'quantum_channels', None) is not None:
        config['quantum_channels'] = args.quantum_channels
    ds_suffix = "" if args.dataset == "optical" else f"_{args.dataset}"
    print(f"Using QVUNet with PyTorch and {config['quantum_backend']} quantum circuits")
    config['partition'] = args.partition
    config['dirichlet_alpha'] = args.alpha
    tc.apply_common_args(config, args)
    qc_suffix = "" if config['quantum_channels'] == 32 else f"_qc{config['quantum_channels']}"
    config.setdefault('q_backend', tc.DEFAULT_Q_BACKEND)
    # Variant tag (e.g. _reupload_L2, _legacy) keeps ansatz variants apart,
    # backend tag ('' for pennylane, _qtorch, _qpergroup) keeps simulators apart.
    vtag = tc.variant_tag(config) + tc.federated_variant_tag(config, quantum=True) + tc.backend_tag(config)
    if args.partition == 'dirichlet':
        part_prefix = f"dirichlet{args.alpha}"
    elif args.partition == 'modality':
        part_prefix = "modality"
    elif args.partition == 'geo_cluster':
        part_prefix = "geocluster"
    else:
        part_prefix = "random"
    default_out = f"results/flood_federated_optical_pytorch_pennylane_{part_prefix}{ds_suffix}{qc_suffix}{vtag}_seed{config['seed']}"
    output_dir = tc.resolve_output_dir(default_out, config, args)
    print(f"Output directory: {output_dir}")

    # Seed python, numpy, torch and cuda once in the driver process. Ray
    # workers reseed per client and round in fit().
    tc.seed_everything(config['seed'], deterministic=False)
    provenance = collect_provenance(seed=config['seed'])
    provenance['q_backend'] = config['q_backend']
    print_provenance(provenance)

    # Set seeds for reproducibility (excluding CudnnModule settings to avoid Ray serialization issues)
    # Note: We'll set seeds in the worker processes to avoid CudnnModule serialization
    
    print(f"Configuration:")
    print(f"  - Base channels: {config['base_channels']}")
    print(f"  - Quantum channels: {config['quantum_channels']}")
    print(f"  - Qubits per group (n_qubits): {config.get('n_qubits', tc.DEFAULT_N_QUBITS)}")
    print(f"  - Quantum family: {config['quantum_backend']}")
    print(f"  - Quantum circuit simulator (q_backend): {config['q_backend']}, "
          f"q_sim_device: {config.get('q_sim_device', tc.DEFAULT_Q_SIM_DEVICE)}")
    print(f"  - Image size: {config['image_size']}")
    print(f"  - Batch size: {config['batch_size']}")
    print(f"  - Clients: {config['num_clients']}")
    print(f"  - Fed rounds: {config['fed_rounds']}")
    print(f"  - Local epochs: {config['local_epochs']}")
    print(f"  - Clients per round: {config['clients_per_round']}")
    
    # Device setup - pass device string instead of device object
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device_str}")
    
    # Load full dataset
    print("\nLoading training data...")
    full_dataset = tc.load_dataset(train_images_dir, train_masks_dir, config)
    full_dataset = tc.cap_samples(full_dataset, config.get('max_samples'), config['seed'])

    # Global held-out validation set carved from the training pool BEFORE
    # partitioning (stratified, seed-determined, identical across quantum,
    # classical and ablation runs), then random IID or label-skew Dirichlet
    # partitioning of the remaining pool with a min-samples-per-client guard.
    print(f"\nSplitting data among {config['num_clients']} clients ({config['partition']} partitioning)...")
    client_index_lists, val_indices, split_info = tc.build_federated_split(full_dataset, config)
    client_datasets = [
        tc.maybe_wrap_augment(Subset(full_dataset, idxs), config, seed=config['seed'] + cid)
        for cid, idxs in enumerate(client_index_lists)
    ]
    val_dataset = Subset(full_dataset, val_indices)
    val_loader = tc.make_loader(val_dataset, config['batch_size'], False, config['seed'])
    print(f"Validation set: {len(val_dataset)} samples")
    
    # Initialize a temporary model to get parameter counts
    print("\nInitializing temporary quantum model for parameter counting...")
    try:
        # Set seed for model initialization
        torch.manual_seed(config['seed'])
        temp_model = tc.build_model(QVUNetSegmentation, config)
        total_params = sum(p.numel() for p in temp_model.parameters())
        trainable_params = sum(p.numel() for p in temp_model.parameters() if p.requires_grad)
        print(f"Model architecture initialized successfully!")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        q_simulator = tc.quantum_simulator_info(temp_model, config)
        print(f"Quantum circuit simulator: {tc.format_quantum_simulator(q_simulator)}")
        # Clean up temporary model
        del temp_model
    except Exception as e:
        print(f"Error initializing model: {e}")
        import traceback
        traceback.print_exc()
        tc.fail_run(output_dir, f"model initialization failed: {e}")
    
    # Create initial parameters for the strategy
    print("\nCreating initial parameters for federated strategy...")
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    np.random.seed(config['seed'])
    temp_model = tc.build_model(QVUNetSegmentation, config)
    initial_parameters = ndarrays_to_parameters(torch_params_to_numpy(temp_model))
    del temp_model  # Clean up temporary model
    
    # Create Flower strategy
    strategy = QuantumFedAvg(
        val_loader=val_loader,
        config=config,
        device_str=device_str,
        output_dir=output_dir,
        fraction_fit=config['clients_per_round'] / config['num_clients'],
        fraction_evaluate=1,  
        min_fit_clients=config['clients_per_round'],
        min_evaluate_clients=1,
        min_available_clients=config['num_clients'],
        accept_failures=False,
        on_fit_config_fn=tc.fit_config_fn,
        initial_parameters=initial_parameters
    )
    
    # Create client function
    client_fn = create_flower_client_fn(client_datasets, config, device_str)
    
    # Resume: restore global parameters and per-round history from the
    # last resumable checkpoint, then run only the remaining rounds. The
    # strategy offsets Flower's 1-based round counter so round numbers (and
    # the per (seed, client, round) client shuffle seeds) match an
    # uninterrupted run.
    strategy.fingerprint = tc.run_fingerprint(config, 'quantum')
    resume_ckpt = tc.load_fed_checkpoint(output_dir, strategy.fingerprint, config.get('resume', True))
    resumed_params, remaining_rounds = tc.apply_fed_resume(strategy, resume_ckpt)
    if resumed_params is not None:
        strategy.initial_parameters = resumed_params
    del resume_ckpt

    if remaining_rounds > 0:
        print(f"\nStarting Flower federated training: rounds {strategy.round_offset + 1}.."
              f"{config['fed_rounds']} ({remaining_rounds} of {config['fed_rounds']})...")
    else:
        print(f"\nAll {config['fed_rounds']} rounds already completed in the checkpoint, "
              f"skipping training")

    # Start Flower simulation
    if remaining_rounds > 0:
        tc.start_flower_simulation(
            client_fn=client_fn,
            num_clients=config['num_clients'],
            config=fl.server.ServerConfig(num_rounds=remaining_rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1.0, "num_gpus": 0.2 if device_str == 'cuda' else 0.0}
        )
    
    print(f"\nFederated training completed!")
    if strategy.failed_rounds:
        tc.fail_run(output_dir, f"{len(strategy.failed_rounds)} federated rounds had client failures "
                                f"(first: round {strategy.failed_rounds[0][0]}, {strategy.failed_rounds[0][2]})")
    if strategy._current_parameters is None and strategy.final_parameters is None:
        tc.fail_run(output_dir, "no aggregated global parameters (every round failed)")
    if len(strategy.round_metrics) == 0:
        print("Warning: no server-side validation round completed; falling back to final_parameters for test evaluation")
    print(f"Best AUC achieved: {strategy.best_performance:.4f}")
    
    # Get best global model (falling back to final parameters if no validation rounds ran) for testing
    selected_params, final_params, used_best = tc.select_federated_eval_parameters(strategy)
    final_test_result = None
    if selected_params is not None:
        final_model = tc.build_model(QVUNetSegmentation, config)
        final_model.to(torch.device(device_str))
        numpy_to_torch_params(final_model, selected_params)
        if used_best:
            print(f"Restored best federated validation parameters from round {strategy.best_round} "
                  f"({strategy.select_metric}={strategy.best_val_score:.4f})")
        
        # Save final training curves
        if strategy.round_metrics:
            print("Saving final training curves...")
            
            # Ensure all metrics have the 'step' key for compatibility
            for i, metrics in enumerate(strategy.round_metrics):
                if 'step' not in metrics:
                    metrics['step'] = i + 1
                    
            save_training_curves(strategy.round_metrics, output_dir, 
                               prefix="flower_fed_", title_prefix="Flower Federated Learning - ")
        
        # Initialize test_result to None in case test data doesn't exist
        test_result = None
        knockout = None
        damping = None
        
        # Test and visualize with restored best global model
        if os.path.exists(test_images_dir):
            print("Loading test data for evaluation and visualization...")
            test_dataset = tc.load_dataset(test_images_dir, test_masks_dir, config)
            test_dataset = tc.cap_samples(test_dataset, config.get('max_samples'), config['seed'])
            test_loader = tc.make_loader(test_dataset, config['batch_size'], False, config['seed'])

            # Evaluate on test set
            print("Evaluating on test set...")
            test_result = evaluate_model(final_model, test_loader, torch.device(device_str))
            print(f"Test Results - Loss: {test_result['loss']:.4f}, "
                  f"Accuracy: {test_result['accuracy']:.4f}, AUC: {test_result['auc']:.4f}, IoU: {test_result['iou']:.4f}, Dice: {test_result['dice']:.4f}")

            final_round = getattr(strategy, 'final_round', None)
            if final_round is None and strategy.round_metrics:
                final_round = strategy.round_metrics[-1].get('step')
            if (
                used_best
                and final_params is not None
                and (strategy.best_round != final_round or not tc.ndarrays_equal(selected_params, final_params))
            ):
                numpy_to_torch_params(final_model, final_params)
                final_test_result = evaluate_model(final_model, test_loader, torch.device(device_str))
                numpy_to_torch_params(final_model, selected_params)
            else:
                final_test_result = dict(test_result)

            if config.get('quantum_knockout_eval'):
                print("Quantum knockout evaluation on the test set...")
                knockout = tc.knockout_eval(final_model, test_loader, torch.device(device_str), evaluate_model,
                                           knockout_seed=config['seed'])

            if config.get('quantum_damping_eval'):
                print("Quantum analytical depolarizing damping evaluation on the test set...")
                damping = tc.damping_eval(final_model, test_loader, torch.device(device_str), evaluate_model,
                                          rates=config.get('quantum_damping_rates'))

            # Log test results to evaluation log file
            with open(strategy.eval_log_path, 'a') as f:
                f.write(f"Final Test Results: Loss={test_result['loss']:.4f}, Accuracy={test_result['accuracy']:.4f}, AUC={test_result['auc']:.4f}, IoU={test_result['iou']:.4f}, Dice={test_result['dice']:.4f}\n")

            if config['save_samples']:
                print("Saving test samples...")
                visualize_results(final_model, test_loader, torch.device(device_str), output_dir,
                                 title_prefix="Flower Federated Test - ",
                                 filename_prefix="flower_fed_test_",
                                 num_samples=config['num_test_samples'])
        elif config['save_samples']:
            print("Test directory not found, using validation data for visualization...")
            print("Saving validation samples...")
            visualize_results(final_model, val_loader, torch.device(device_str), output_dir,
                             title_prefix="Flower Federated Validation - ",
                             filename_prefix="flower_fed_val_",
                             num_samples=config['num_val_samples'])
        
        if test_result is None:
            tc.fail_run(output_dir, "no test evaluation (test set missing or save_samples disabled)")

        # Save comprehensive summary (completed runs only)
        if test_result is not None:
            print("Saving results summary...")
            summary_path = os.path.join(output_dir, "results", "summary.txt")
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)
            
            with open(summary_path, 'w') as f:
                f.write("Flower Federated Quantum Flood Segmentation Results Summary\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Model: QVUNet (quantum family: {config['quantum_backend']})\n")
                f.write(f"Quantum circuit simulator: {tc.format_quantum_simulator(q_simulator)}\n")
                f.write(f"Quantum channels: {config['quantum_channels']}\n")
                f.write(f"Qubits per group (n_qubits): {config.get('n_qubits', tc.DEFAULT_N_QUBITS)}\n")
                b_target, b_actual = tc.bottleneck_param_counts(config, 'quantum')
                f.write(f"Bottleneck parameters (target / actual): {b_target} / {b_actual}\n")
                f.write(f"Skip modulation: {config.get('skip_modulation', tc.DEFAULT_SKIP_MODULATION)}\n")
                f.write(f"Base channels: {config['base_channels']}\n")
                f.write(f"Image size: {config['image_size']}\n")
                f.write(f"Federated rounds: {config['fed_rounds']}\n")
                f.write(f"Checkpoint selection metric: {strategy.select_metric} (best round: {strategy.best_round})\n")
                f.write(f"Number of clients: {config['num_clients']}\n")
                f.write(f"Clients per round: {config['clients_per_round']}\n")
                f.write(f"Local epochs: {config['local_epochs']}\n")
                for line in split_info:
                    f.write(line + "\n")
                f.write(f"Total parameters: {total_params:,}\n")
                f.write(f"Trainable parameters: {trainable_params:,}\n")
                comm_tel = tc.compute_comm_compression_telemetry(selected_params if selected_params is not None else total_params, config)
                f.write(
                    f"Communication compression: {comm_tel['comm_compression']} "
                    f"({comm_tel['upload_bytes_per_client_round']:,} bytes / "
                    f"{comm_tel['upload_mib_per_client_round']:.2f} MiB per client/round, "
                    f"ratio={comm_tel['compression_ratio']:.4f})\n"
                )
                f.write(f"Best AUC achieved: {strategy.best_performance:.4f}\n\n")
                
                if strategy.round_metrics:
                    best_metrics = strategy.best_val_metrics or strategy.round_metrics[-1]
                    final_metrics = strategy.round_metrics[-1]
                    f.write(f"Best Validation Results (round {strategy.best_round}):\n")
                    f.write(f"  Loss: {best_metrics['loss']:.4f}\n")
                    f.write(f"  Accuracy: {best_metrics['accuracy']:.4f}\n")
                    f.write(f"  AUC: {best_metrics['auc']:.4f}\n")
                    f.write(f"  IoU: {best_metrics['iou']:.4f}\n")
                    f.write(f"  Dice: {best_metrics['dice']:.4f}\n\n")
                    f.write("Final Validation Results:\n")
                    f.write(f"  Loss: {final_metrics['loss']:.4f}\n")
                    f.write(f"  Accuracy: {final_metrics['accuracy']:.4f}\n")
                    f.write(f"  AUC: {final_metrics['auc']:.4f}\n")
                    f.write(f"  IoU: {final_metrics['iou']:.4f}\n")
                    f.write(f"  Dice: {final_metrics['dice']:.4f}\n\n")

                # Add test results if available
                if test_result is not None:
                    f.write("Test Results:\n")
                    f.write(f"  Loss: {test_result['loss']:.4f}\n")
                    f.write(f"  Accuracy: {test_result['accuracy']:.4f}\n")
                    f.write(f"  AUC: {test_result['auc']:.4f}\n")
                    f.write(f"  IoU: {test_result['iou']:.4f}\n")
                    f.write(f"  Dice: {test_result['dice']:.4f}\n\n")
                if config.get('quantum_knockout_eval'):
                    f.write(tc.format_knockout(knockout))
                if config.get('quantum_damping_eval'):
                    f.write(tc.format_damping_eval(damping))
                
                f.write("Training completed successfully with Flower federated framework.\n")
                f.write("\n" + format_provenance(provenance))
            
            print(f"Results summary saved to: {summary_path}")
    
    # Canonical per-run metrics (analysis reads this, not the Excel file).
    final_val = strategy.round_metrics[-1] if strategy.round_metrics else None
    best_val = strategy.best_val_metrics or final_val
    tc.write_metrics_json(
        output_dir, script=os.path.basename(__file__), training="federated", model_type="quantum",
        config=config, val_metrics=best_val, best_val_metrics=best_val,
        final_val_metrics=final_val, test_metrics=test_result,
        best_val_test_metrics=test_result, final_test_metrics=final_test_result,
        history=strategy.round_metrics, total_params=total_params,
        best_val_auc=strategy.best_performance,
        best_val_score=strategy.best_val_score, best_round=strategy.best_round,
        knockout=knockout if config.get('quantum_knockout_eval') else None,
        damping_eval=damping if config.get('quantum_damping_eval') else None,
        provenance=provenance, q_simulator=q_simulator,
        extra={
            'resumed_from_round': strategy.resumed_from_round,
            **tc.compute_comm_compression_telemetry(
                selected_params if selected_params is not None else total_params, config
            ),
        })

    # Shared Excel summary: best effort, a tracker failure never fails the run.
    excel_config = {**config, 'total_params': total_params}
    tc.safe_tracker_call(
        save_results_to_excel,
        demo_name=f"Federated Quantum Torch{qc_suffix}",
        framework="torch",
        training="federated",
        variant="quantum",
        val_metrics=best_val,
        test_metrics=test_result,
        config=excel_config,
        dataset=args.dataset,
        provenance=provenance,
    )

    print(f"\nFlower federated demo completed successfully! All results saved in: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()