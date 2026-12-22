import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from cross import *
torch.use_deterministic_algorithms(True)
torch.manual_seed(1221)
