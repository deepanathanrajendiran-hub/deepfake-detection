import cv2
import os
from pathlib import Path
from tqdm import tqdm
import random

def extract_frames(video_path, output_dir, num_frames=15):
    """Extract evenly spaced frames from video"""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames < num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    
    os.makedirs(output_dir, exist_ok=True)
    video_name = video_path.stem
    
    extracted = 0
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            out_path = os.path.join(output_dir, f"{video_name}_frame{idx:04d}.jpg")
            cv2.imwrite(out_path, frame)
            extracted += 1
    
    cap.release()
    return extracted

def main():
    base_path = Path("/workspace/deepfake-detection/data/faceforensics")
    output_base = Path("/workspace/deepfake-detection/data/ff_frames")
    
    # Define paths
    datasets = {
        "real": base_path / "original_sequences/youtube/c23/videos",
        "Deepfakes": base_path / "manipulated_sequences/Deepfakes/c23/videos",
        "Face2Face": base_path / "manipulated_sequences/Face2Face/c23/videos",
        "FaceSwap": base_path / "manipulated_sequences/FaceSwap/c23/videos",
        "NeuralTextures": base_path / "manipulated_sequences/NeuralTextures/c23/videos",
    }
    
    for label, video_dir in datasets.items():
        if not video_dir.exists():
            print(f"Skipping {label} - path not found: {video_dir}")
            continue
        
        # Output: real stays "real", others go to "fake" subfolder with method name
        if label == "real":
            output_dir = output_base / "real"
        else:
            output_dir = output_base / "fake" / label
        
        videos = list(video_dir.glob("*.mp4"))
        print(f"\nProcessing {label}: {len(videos)} videos → {output_dir}")
        
        total_frames = 0
        for video in tqdm(videos, desc=label):
            frames = extract_frames(video, output_dir, num_frames=15)
            total_frames += frames
        
        print(f"  Extracted {total_frames} frames")

    # Summary
    print("\n=== SUMMARY ===")
    for split in ["real", "fake"]:
        split_path = output_base / split
        if split_path.exists():
            if split == "fake":
                for method in split_path.iterdir():
                    count = len(list(method.glob("*.jpg")))
                    print(f"{split}/{method.name}: {count} frames")
            else:
                count = len(list(split_path.glob("*.jpg")))
                print(f"{split}: {count} frames")

if __name__ == "__main__":
    main()
