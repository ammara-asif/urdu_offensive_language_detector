"""
MLflow Tracking Module

Handles experiment tracking, logging metrics, and model registration with MLflow.
Simplifies the integration of MLflow into the training pipeline.
"""

import os
from typing import Dict, Any, Optional
import mlflow
import mlflow.sklearn
from config.config import (
    MLFLOW_ENABLED,
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_RUN_NAME_PREFIX,
    MLFLOW_DIR
)


class MLflowTracker:
    """Manages MLflow experiment tracking and logging."""
    
    def __init__(self, experiment_name: str = MLFLOW_EXPERIMENT_NAME):
        """
        Initialize MLflow tracker.
        
        Args:
            experiment_name: Name of the MLflow experiment
        """
        self.experiment_name = experiment_name
        self.run_id = None
        
        if MLFLOW_ENABLED:
            self._setup_mlflow()
    
    def _setup_mlflow(self) -> None:
        """Setup MLflow configuration."""
        try:
            # Set tracking URI
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            
            # Set experiment
            mlflow.set_experiment(self.experiment_name)
            
            print(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
            print(f"MLflow experiment: {self.experiment_name}")
        except Exception as e:
            print(f"Warning: Failed to setup MLflow: {e}")
    
    def start_run(self, run_name: Optional[str] = None, 
                  tags: Optional[Dict[str, str]] = None) -> None:
        """
        Start a new MLflow run.
        
        Args:
            run_name: Name for the run
            tags: Dictionary of tags to log
        """
        if not MLFLOW_ENABLED:
            return
        
        try:
            mlflow.start_run(run_name=run_name)
            self.run_id = mlflow.active_run().info.run_id
            
            if tags:
                mlflow.set_tags(tags)
            
            print(f"Started MLflow run: {self.run_id}")
        except Exception as e:
            print(f"Warning: Failed to start run: {e}")
    
    def end_run(self) -> None:
        """End the current MLflow run."""
        if not MLFLOW_ENABLED:
            return
        
        try:
            mlflow.end_run()
            print(f"Ended MLflow run: {self.run_id}")
        except Exception as e:
            print(f"Warning: Failed to end run: {e}")
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters.
        
        Args:
            params: Dictionary of parameter names and values
        """
        if not MLFLOW_ENABLED:
            return
        
        try:
            for key, value in params.items():
                mlflow.log_param(key, value)
        except Exception as e:
            print(f"Warning: Failed to log params: {e}")
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Optional step/epoch number
        """
        if not MLFLOW_ENABLED:
            return
        
        try:
            for key, value in metrics.items():
                mlflow.log_metric(key, value, step=step)
        except Exception as e:
            print(f"Warning: Failed to log metrics: {e}")
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """
        Log an artifact (file or directory).
        
        Args:
            local_path: Path to the local file or directory
            artifact_path: Optional path within artifacts
        """
        if not MLFLOW_ENABLED:
            return
        
        try:
            if os.path.isfile(local_path):
                mlflow.log_artifact(local_path, artifact_path)
            elif os.path.isdir(local_path):
                mlflow.log_artifacts(local_path, artifact_path)
        except Exception as e:
            print(f"Warning: Failed to log artifact: {e}")
    
    def log_model(self, model, model_name: str) -> None:
        """
        Log a scikit-learn model.
        
        Args:
            model: Trained scikit-learn model
            model_name: Name for the model
        """
        if not MLFLOW_ENABLED:
            return
        
        try:
            mlflow.sklearn.log_model(model, model_name)
            print(f"Logged model: {model_name}")
        except Exception as e:
            print(f"Warning: Failed to log model: {e}")
    
    def get_experiment_info(self) -> Dict[str, Any]:
        """
        Get information about the current experiment.
        
        Returns:
            Dictionary with experiment information
        """
        if not MLFLOW_ENABLED:
            return {}
        
        try:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment:
                return {
                    'experiment_id': experiment.experiment_id,
                    'experiment_name': experiment.name,
                    'artifact_location': experiment.artifact_location
                }
        except Exception as e:
            print(f"Warning: Failed to get experiment info: {e}")
        
        return {}


def setup_mlflow_tracking(experiment_name: str = MLFLOW_EXPERIMENT_NAME) -> MLflowTracker:
    """
    Convenience function to setup MLflow tracking.
    
    Args:
        experiment_name: Name of the experiment
        
    Returns:
        MLflowTracker instance
    """
    return MLflowTracker(experiment_name)
