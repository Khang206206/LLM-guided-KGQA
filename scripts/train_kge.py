"""Pretrain ConvE on processed/<dataset>/kb.tsv -> $KGQA_OUTPUT_DIR/kge/<dataset>/conve.pt"""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kge/conve.yaml")
    ap.add_argument("--dataset", required=True)
    ap.parse_args()
    raise NotImplementedError("TODO: implement kgqa.kge (reference: salesforce/MultiHopKG, src/emb)")
