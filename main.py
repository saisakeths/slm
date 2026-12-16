import modal
# from config.logging_config import setup_logging
# import logging

# setup_logging()
# logger = logging.getLogger(__spec__.name)

APP_NAME = "slm-trainer"
_REPO_IGNORE = [
    ".git/**",
    "build/**",
    ".cursor/**",
    ".vs/**",
    "**/__pycache__/**",
    "**/.venv/**",
    "**/venv/**",
    ".gitignore",
    "README.md",
    "next_steps.txt",
    "logs/**"
]

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements('requirements.txt')
    .add_local_dir(
        '.', 
        remote_path="/root/slm",
        ignore=_REPO_IGNORE
    )
)

volume = modal.Volume.from_name(
    "slm-dataset",
    create_if_missing=True
)

@app.function(
    image=image,
    timeout=6*3600,
    cpu=8,
    memory=6144,
    nonpreemptible=True,
    volumes={'/data':volume}
)
def _preprocess_data(hf_dataset_path: str):
    import sys
    sys.path.insert(0, '/root/slm')

    from scripts.preprocess_data import main as preprocess_data

    dataset_name = hf_dataset_path.split('/')[-1]
    preprocess_data(hf_dataset_path, output_dir=f'/data/{dataset_name}', volume=volume)
    #commit makes the volume persistant
    # volume.commit()

@app.function(
    image=image,
    timeout=6*3600,
    gpu='L4',
    volumes={'/data':volume},
    env={"CUDA_LAUNCH_BLOCKING": "1"}
)
def train_model_remotely(hf_dataset_path: str):
    import sys
    sys.path.insert(0, '/root/slm')

    dataset_name = hf_dataset_path.split('/')[-1]
    from scripts.train import main as train_model

    train_model(hf_dataset_name=dataset_name, output_dir=f"/data/models/", volume=volume)



@app.local_entrypoint()
def main(hf_dataset_path: str):
    # logger.info(f"Enter, hf_dataset_path={hf_dataset_path}")
    # _preprocess_data.remote(hf_dataset_path)
    train_model_remotely.remote(hf_dataset_path)
