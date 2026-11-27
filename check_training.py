import torch

checkpoint_path = "d:/jasmine-flower-detection/runs/train/20261126_185640/checkpoints/latest.pth"
checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("=" * 60)
print("TRAINING STATUS CHECK")
print("=" * 60)
print(f"Completed Epochs: {checkpoint['epoch'] + 1} / 100")
print(f"Best Validation Loss: {checkpoint['best_val_loss']:.4f}")
print(f"Total Train Losses: {len(checkpoint['train_losses'])}")
print(f"Total Val Losses: {len(checkpoint['val_losses'])}")
print()

if len(checkpoint['train_losses']) >= 100:
    print("✓ Training COMPLETED!")
else:
    print(f"⚠ Training INCOMPLETE - Stopped at epoch {checkpoint['epoch'] + 1}")
    print("  The model may have been interrupted.")
    print("  You can resume training or use the best checkpoint available.")

print()
print("Latest Training Losses (last 5 epochs):")
for i, (train_loss, val_loss) in enumerate(zip(checkpoint['train_losses'][-5:], checkpoint['val_losses'][-5:]), start=len(checkpoint['train_losses'])-4):
    print(f"  Epoch {i}: Train={train_loss:.2f}, Val={val_loss:.2f}")

print("=" * 60)
