import mlflow
import os

from climatextract.params import MlflowParams

# This class is responsible for setting up the MLflow experiment


class Experiment:
    """
    This class is responsible for setting up the MLflow experiment.
    """

    def __init__(self, mlflow_params: MlflowParams, tracking_uri: str):
        self.mlflow_params = mlflow_params
        self.tracking_uri = tracking_uri

    def setup_experiment(self) -> None:
        """
        Sets up the MLflow experiment with the given parameters.
        """
        # Use provided tracking_uri
        uri = self.tracking_uri
        mlflow.set_tracking_uri(uri)

        self.get_or_create_experiment(
            self.mlflow_params.mlflow_experiment_path)

    def get_or_create_experiment(self, experiment_name):
        """
        This function checks if an experiment with the given name exists in the MLflow server.
        If it exists, it sets this experiment as the active one.
        If it does not exist, it creates a new experiment with the specified name.
        """
        # Check if the experiment already exists
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if experiment:
            # Experiment exists, set it as the active experiment
            pass
        else:
            # Experiment does not exist, create it
            mlflow.create_experiment(experiment_name)

        # Set the experiment as the active one
        mlflow.set_experiment(experiment_name)
