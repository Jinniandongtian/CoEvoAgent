# CUDA 11 runtime paths for the Youyun venv; does not change the system driver.
export LD_LIBRARY_PATH="/root/autodl-tmp/sw-venv/lib/cuda-compat:/root/autodl-tmp/sw-venv/lib/python3.10/site-packages/torch/lib:/root/autodl-tmp/sw-venv/lib/python3.10/site-packages/nvidia/cusparse/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
