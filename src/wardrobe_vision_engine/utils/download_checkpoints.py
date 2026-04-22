"""
Helper script to download SAM checkpoint files.
"""

import os
import urllib.request
from pathlib import Path

SAM_CHECKPOINTS = {
    "vit_b": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "filename": "sam_vit_b_01ec64.pth",
        "size_mb": 375
    },
    "vit_l": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "filename": "sam_vit_l_0b3195.pth",
        "size_mb": 1200
    },
    "vit_h": {
        "url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "filename": "sam_vit_h_4b8939.pth",
        "size_mb": 2400
    }
}

def download_file(url, filepath, model_name):
    """Download a file with progress."""
    print(f"Downloading {model_name} checkpoint ({SAM_CHECKPOINTS[model_name]['size_mb']} MB)...")
    print(f"URL: {url}")
    print(f"Destination: {filepath}")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rProgress: {percent}%", end='', flush=True)
    
    try:
        urllib.request.urlretrieve(url, filepath, progress_hook)
        print(f"\n✓ Successfully downloaded {filepath}")
        return True
    except Exception as e:
        print(f"\n✗ Error downloading: {e}")
        return False

def main():
    """Download SAM checkpoints."""
    # Create cache directory
    cache_dir = Path.home() / ".cache" / "sam"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Also create local models directory
    local_models_dir = Path.cwd() / "models"
    local_models_dir.mkdir(exist_ok=True)
    
    print("SAM Checkpoint Downloader")
    print("=" * 50)
    print("\nAvailable models:")
    for model_name, info in SAM_CHECKPOINTS.items():
        print(f"  {model_name}: {info['filename']} ({info['size_mb']} MB)")
    
    print("\nWhich model would you like to download?")
    print("1. vit_b (375 MB) - Recommended for speed")
    print("2. vit_l (1.2 GB) - Balanced")
    print("3. vit_h (2.4 GB) - Best accuracy")
    print("4. All models")
    print("5. Cancel")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    models_to_download = []
    if choice == "1":
        models_to_download = ["vit_b"]
    elif choice == "2":
        models_to_download = ["vit_l"]
    elif choice == "3":
        models_to_download = ["vit_h"]
    elif choice == "4":
        models_to_download = ["vit_b", "vit_l", "vit_h"]
    else:
        print("Cancelled.")
        return
    
    for model_name in models_to_download:
        info = SAM_CHECKPOINTS[model_name]
        filename = info["filename"]
        
        # Try cache directory first
        cache_path = cache_dir / filename
        local_path = local_models_dir / filename
        
        # Check if already exists
        if cache_path.exists():
            print(f"\n✓ {model_name} checkpoint already exists at {cache_path}")
            continue
        if local_path.exists():
            print(f"\n✓ {model_name} checkpoint already exists at {local_path}")
            continue
        
        # Download to cache directory
        if download_file(info["url"], cache_path, model_name):
            # Also create symlink in local models directory
            try:
                if not local_path.exists():
                    local_path.symlink_to(cache_path)
            except:
                pass  # Symlink might fail on some systems, that's okay
    
    print("\n" + "=" * 50)
    print("Download complete!")
    print(f"\nCheckpoints saved to:")
    print(f"  - {cache_dir}")
    print(f"  - {local_models_dir}")
    print("\nYou can now use SAM Interactive Segmentation!")

if __name__ == "__main__":
    main()

