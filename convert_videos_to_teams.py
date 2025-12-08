#!/usr/bin/env python3
"""
Convert video files to Teams-compatible MP4 format (H.264 codec).
This script converts videos in the recordings directory to a format
that can be played directly in Microsoft Teams.
"""

import subprocess
import sys
from pathlib import Path
import os

# Recordings directory
RECORDINGS_DIR = Path(__file__).parent / "recordings"


def check_ffmpeg():
    """Check if ffmpeg is installed."""
    try:
        subprocess.run(['ffmpeg', '-version'], 
                      stdout=subprocess.PIPE, 
                      stderr=subprocess.PIPE, 
                      check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def check_file_validity(input_path):
    """Check if a video file is valid and can be read."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', str(input_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5
        )
        return result.returncode == 0
    except:
        return False


def convert_video(input_path, output_path=None, overwrite=False, force=False):
    """
    Convert a video file to Teams-compatible MP4 format.
    
    Args:
        input_path: Path to input video file
        output_path: Path to output file (optional, auto-generated if None)
        overwrite: Whether to overwrite existing output file
        force: Force conversion even if file appears corrupted
    
    Returns:
        True if conversion successful, False otherwise
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return False
    
    # Check file validity (unless forced)
    if not force:
        print(f"Checking file validity: {input_path.name}...", end=' ')
        if not check_file_validity(input_path):
            print("File appears corrupted or incomplete.")
            print("  Tip: Use --force flag to attempt recovery")
            return False
        print("OK")
    
    # Generate output path if not provided
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_teams.mp4"
    else:
        output_path = Path(output_path)
    
    # Check if output already exists
    if output_path.exists() and not overwrite:
        print(f"Output file already exists: {output_path}")
        print("Use --overwrite flag to overwrite, or delete the file first.")
        return False
    
    print(f"Converting: {input_path.name}")
    print(f"Output: {output_path.name}")
    
    # FFmpeg command for Teams-compatible MP4 (H.264)
    # -c:v libx264: Use H.264 video codec
    # -preset medium: Balance between speed and compression
    # -crf 23: Quality setting (18-28 range, 23 is good quality)
    # -c:a aac: Use AAC audio codec
    # -movflags +faststart: Enable fast start for web playback
    # -pix_fmt yuv420p: Ensure compatibility with all players
    # -ignore_errors: Try to recover from errors in corrupted files
    # -err_detect ignore_err: Ignore decoding errors
    cmd = [
        'ffmpeg',
        '-err_detect', 'ignore_err',  # Ignore decoding errors
        '-i', str(input_path),
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '23',
        '-c:a', 'aac',
        '-b:a', '128k',
        '-movflags', '+faststart',
        '-pix_fmt', 'yuv420p',
        '-fps_mode', 'passthrough',  # Don't duplicate or drop frames
        '-y' if overwrite else '-n',  # Overwrite or don't overwrite
        str(output_path)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if result.returncode == 0:
            print(f"✓ Successfully converted: {output_path.name}")
            # Show file sizes
            input_size = input_path.stat().st_size / (1024 * 1024)
            output_size = output_path.stat().st_size / (1024 * 1024)
            print(f"  Input size: {input_size:.2f} MB")
            print(f"  Output size: {output_size:.2f} MB")
            return True
        else:
            print(f"✗ Conversion failed:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"✗ Error during conversion: {e}")
        return False


def convert_all_videos(directory=None, overwrite=False, force=False):
    """
    Convert all video files in a directory.
    
    Args:
        directory: Directory to search (default: recordings directory)
        overwrite: Whether to overwrite existing output files
        force: Force conversion of corrupted files
    """
    if directory is None:
        directory = RECORDINGS_DIR
    else:
        directory = Path(directory)
    
    if not directory.exists():
        print(f"Error: Directory not found: {directory}")
        return
    
    # Video file extensions to look for
    video_extensions = {'.avi', '.mov', '.mkv', '.flv', '.wmv', '.mp4'}
    
    # Find all video files
    video_files = []
    for ext in video_extensions:
        video_files.extend(directory.glob(f"*{ext}"))
    
    # Filter out already converted files
    video_files = [f for f in video_files if not f.name.endswith('_teams.mp4')]
    
    if not video_files:
        print(f"No video files found in {directory}")
        return
    
    print(f"Found {len(video_files)} video file(s) to convert")
    if force:
        print("Force mode: Will attempt to recover corrupted files\n")
    else:
        print()
    
    successful = 0
    failed = 0
    
    for video_file in video_files:
        print(f"\n[{video_files.index(video_file) + 1}/{len(video_files)}]")
        if convert_video(video_file, overwrite=overwrite, force=force):
            successful += 1
        else:
            failed += 1
    
    print(f"\n{'='*50}")
    print(f"Conversion complete:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"{'='*50}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert videos to Teams-compatible MP4 format (H.264)'
    )
    parser.add_argument(
        'input',
        nargs='?',
        help='Input video file (if not provided, converts all videos in recordings/)'
    )
    parser.add_argument(
        '-o', '--output',
        help='Output file path (auto-generated if not provided)'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing output files'
    )
    parser.add_argument(
        '--directory',
        help='Directory to convert all videos from (default: recordings/)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force conversion of corrupted/incomplete files (attempt recovery)'
    )
    
    args = parser.parse_args()
    
    # Check if ffmpeg is available
    if not check_ffmpeg():
        print("Error: ffmpeg is not installed or not in PATH")
        print("\nTo install ffmpeg:")
        print("  Ubuntu/Debian: sudo apt-get install ffmpeg")
        print("  macOS: brew install ffmpeg")
        print("  Windows: Download from https://ffmpeg.org/download.html")
        sys.exit(1)
    
    # Convert single file or all files
    if args.input:
        # Convert single file
        convert_video(args.input, args.output, args.overwrite, args.force)
    else:
        # Convert all files in directory
        convert_all_videos(args.directory, args.overwrite, args.force)


if __name__ == "__main__":
    main()

