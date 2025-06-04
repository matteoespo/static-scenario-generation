import cv2
import os

def extract_frames(video_path, output_folder, frame_interval=1):
    """
    Extracts frames from an MP4 video at a specified interval.
    """

    try:
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        video = cv2.VideoCapture(video_path)

        if not video.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = video.read()

            if not ret:
                break  # End of video

            if frame_count % frame_interval == 0:
                frame_filename = f"frame_{saved_count:06d}.jpg"  # Or .png
                frame_path = os.path.join(output_folder, frame_filename)
                cv2.imwrite(frame_path, frame)
                saved_count += 1

            frame_count += 1

        video.release()
        print(f"Extracted {saved_count} frames to {output_folder}")

    except Exception as e:
        print(f"An error occurred: {e}")

# input & output def
video_file = "edgar_garching.mp4"
output_dir = "frames"

#extract_frames(video_file, output_dir, frame_interval=30) #extract every 30 frames.
extract_frames(video_file, output_dir) #extract every frame.