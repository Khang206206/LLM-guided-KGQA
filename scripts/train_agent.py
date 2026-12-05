"""Train the RL agent with REINFORCE. Saves a checkpoint every epoch; --resume continues from the last one."""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent/pprr.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.parse_args()
    raise NotImplementedError("TODO: implement kgqa.agent (reference: salesforce/MultiHopKG, src/rl)")
