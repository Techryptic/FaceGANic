import os
from typing import List, Dict, Any

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKFLOW_DIR = os.path.join(ROOT_DIR, 'workflow')

execution_providers = ['CUDAExecutionProvider']
execution_threads = 4
max_memory = 4
face_enhancer_enabled = False
