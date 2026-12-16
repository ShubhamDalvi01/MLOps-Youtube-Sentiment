import json
import logging
import os
import mlflow

# Setup logging
logger = logging.getLogger('model_registration')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def main():
    # Force local SQLite tracking backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
    info_path = os.path.join(root_dir, 'experiment_info.json')

    if not os.path.exists(info_path):
        raise FileNotFoundError(f"{info_path} not found. Run model_evaluation first.")

    with open(info_path, 'r') as f:
        model_info = json.load(f)

    logger.debug('Model info loaded from experiment_info.json')

    run_id = model_info['run_id']
    model_uri = f"runs:/{run_id}/lgbm_model"
    model_name = "YouTube_Sentiment_LGBM"

    # Register model in local MLflow registry
    registered_model = mlflow.register_model(model_uri=model_uri, name=model_name)
    logger.debug('Model registered successfully with version: %s', registered_model.version)

if __name__ == '__main__':
    main()