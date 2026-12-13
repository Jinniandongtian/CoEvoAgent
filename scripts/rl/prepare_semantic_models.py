"""Prepare the exact FastEmbed cache; experiments themselves stay offline."""
import argparse
import os
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true',help='Explicitly permit downloading missing files')
    args=parser.parse_args()
    if args.download:
        os.environ['HF_HUB_OFFLINE']='0'
        from fastembed import TextEmbedding
        from skillweaver.retrieval.hybrid_router import FASTEMBED_CACHE_DIR
        model=TextEmbedding('BAAI/bge-small-en-v1.5',cache_dir=str(FASTEMBED_CACHE_DIR),providers=['CPUExecutionProvider'],threads=2)
        list(model.embed(['validate semantic model installation']))
    from skillweaver.retrieval.hybrid_router import preflight_semantic_model
    print(json.dumps(preflight_semantic_model(),indent=2))

if __name__=='__main__':main()
