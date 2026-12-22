"""gpart: multi-objective graph partitioning with GNN + reinforcement learning."""
import os
import warnings

# Some machines have TensorFlow installed; PyG may import it indirectly and print a lot of noise.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Protobuf gencode version.*")

__version__ = "0.1.0"
