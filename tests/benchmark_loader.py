import time
import torch
from src.convnext_utils import load_convnext_config
from src.convnext_dataset import build_convnext_dataloaders

def main():
    cfg = load_convnext_config("configs/convnext_small.yaml")
    
    for nw in [0, 2, 4]:
        print(f"\n--- Testing num_workers={nw} ---")
        t0 = time.time()
        train_loader, _, _, _, _ = build_convnext_dataloaders(cfg, num_workers=nw)
        build_time = time.time() - t0
        print(f"DataLoader built in {build_time:.2f}s")
        
        t_batch_start = time.time()
        for i, (imgs, targets) in enumerate(train_loader):
            if i == 30:
                break
        elapsed = time.time() - t_batch_start
        img_sec = (30 * 32) / elapsed
        print(f"30 batches ({30*32} images) took {elapsed:.2f}s ({img_sec:.1f} img/s)")
        print(f"Estimated full epoch (1,204 batches) time: {(1204 / 30) * elapsed / 60:.2f} minutes")

if __name__ == "__main__":
    main()
