#!/usr/bin/env python3
"""
Clean up corrupted video files that cannot be played.
Identifies and optionally deletes MP4 files missing the moov atom.
"""

import subprocess
from pathlib import Path

RECORDINGS_DIR = Path(__file__).parent / "recordings"


def check_video_validity(video_path):
    """Check if a video file is valid."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', str(video_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5
        )
        return result.returncode == 0
    except:
        return False


def find_corrupted_videos(directory):
    """Find corrupted video files."""
    corrupted = []
    valid = []
    
    if not directory.exists():
        print(f"Directory not found: {directory}")
        return corrupted, valid
    
    video_files = list(directory.glob("*.mp4"))
    
    for video_file in video_files:
        if check_video_validity(video_file):
            valid.append(video_file)
        else:
            corrupted.append(video_file)
    
    return corrupted, valid


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Clean up corrupted video files')
    parser.add_argument(
        '--delete',
        action='store_true',
        help='Delete corrupted files (default: just list them)'
    )
    parser.add_argument(
        '--directory',
        type=Path,
        default=RECORDINGS_DIR,
        help='Directory to check (default: recordings/)'
    )
    
    args = parser.parse_args()
    
    print(f"Scanning {args.directory} for corrupted videos...\n")
    
    corrupted, valid = find_corrupted_videos(args.directory)
    
    print(f"Found {len(valid)} valid video(s)")
    print(f"Found {len(corrupted)} corrupted video(s)\n")
    
    if corrupted:
        print("Corrupted files:")
        total_size = 0
        for video_file in corrupted:
            size = video_file.stat().st_size / (1024 * 1024)
            total_size += size
            print(f"  - {video_file.name} ({size:.2f} MB)")
        
        print(f"\nTotal corrupted: {len(corrupted)} files, {total_size:.2f} MB")
        
        if args.delete:
            print("\nDeleting corrupted files...")
            for video_file in corrupted:
                video_file.unlink()
                print(f"  Deleted: {video_file.name}")
            print(f"\n✓ Deleted {len(corrupted)} corrupted file(s)")
        else:
            print("\nUse --delete to remove these files")
    else:
        print("No corrupted files found!")


if __name__ == "__main__":
    main()

