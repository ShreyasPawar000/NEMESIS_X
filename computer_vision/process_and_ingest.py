import sys
import json
import requests
import urllib.request
from collections import defaultdict
from pathlib import Path

from video_processor import process_video


def send_frame(api_url, payload):
    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        api_url + "/api/v1/ingest",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))

def upload_video_assets(api_url, video_id, video_path, tracking_json):

    if not video_path or not Path(video_path).exists():
        raise FileNotFoundError("Tracked video was not generated.")

    if not Path(tracking_json).exists():
        raise FileNotFoundError("Tracking JSON was not generated.")

    print("Uploading tracked video and tracking JSON to backend...")

    with open(video_path, "rb") as video_file, \
         open(tracking_json, "rb") as json_file:

        response = requests.post(
            api_url + "/api/v1/videos/upload",
            data={"video_id": video_id},
            files={
                "tracked_video": (
                    Path(video_path).name,
                    video_file
                ),
                "tracking_json": (
                    Path(tracking_json).name,
                    json_file,
                    "application/json"
                )
            },
            timeout=300
        )

    response.raise_for_status()

    print("Video assets uploaded successfully!")
    return response.json()


def main():

    video_path = Path(sys.argv[1])
    api_url = sys.argv[2].rstrip("/")
    video_id = sys.argv[3]

    print("Starting NEMESIS-X video analysis...")

    result = process_video(video_path, video_id)
    upload_video_assets(
    api_url,
    video_id,
    result["tracked_video_path"],
    result["tracking_json"]
)

    frames = defaultdict(list)
    timestamps = {}

    for record in result["records"]:
        frame_id = record["frame"]
        frames[frame_id].append(record)
        timestamps.setdefault(frame_id, record["timestamp"])

    alerts = []
    sent = 0

    print("Sending detections to reasoning engine...")

    # Get all processed frame IDs (including empty frames)
    processed_frame_ids = result.get("processed_frame_ids", [])
    frame_stride = result.get("frame_stride", 2)

    # Create timestamp lookup for empty frames
    # Calculate timestamp for each frame index based on original video
    fps = result["fps"]
    for frame_id in processed_frame_ids:
        if frame_id not in timestamps:
            timestamps[frame_id] = round((frame_id - 1) * frame_stride / fps, 3)

    for frame_id in sorted(processed_frame_ids):

        detections = []

        for record in frames[frame_id]:

            x1, y1, x2, y2 = record["bbox"]

            detections.append({
                "track_id": record["track_id"],
                "label": record["object"],
                "confidence": record["confidence"],
                "bbox": [
                    x1 / result["width"],
                    y1 / result["height"],
                    x2 / result["width"],
                    y2 / result["height"]
                ]
            })

        payload = {
            "video_id": video_id,
            "frame_id": frame_id,
            "timestamp": timestamps[frame_id],
            "detections": detections,
            "frame_embedding": None
        }

        response = send_frame(api_url, payload)
        sent += 1

        if response.get("alert"):
            alerts.append(response["alert"])

        if sent % 100 == 0:
            print(f"Frames transmitted: {sent}")

    empty_frame_count = sum(1 for fid in processed_frame_ids if fid not in frames)
    summary = {
        "video_id": video_id,
        "processed_frames": result["processed_frames"],
        "detection_records": result["detection_records"],
        "unique_tracks": result["unique_tracks"],
        "frames_sent": sent,
        "empty_frames_sent": empty_frame_count,
        "alerts": alerts
    }

    print("\nNEMESIS_X_RESULT=" + json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("PROCESSING_ERROR:", str(error))
        sys.exit(1)