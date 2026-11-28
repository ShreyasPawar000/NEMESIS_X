import uuid
from typing import List, Optional

from app.schemas import FramePayload, AnomalyAlert
from app.services.interaction_analyzer import InteractionEvent


class EvidenceReasoner:

    @staticmethod
    def generate_alert(
        window: List[FramePayload],
        score: float,
        video_id: str,
        score_history: Optional[List[dict]] = None,
        interaction_event: Optional[InteractionEvent] = None
    ) -> AnomalyAlert:

        if not window:
            raise ValueError(
                "Cannot generate evidence from an empty window."
            )

        frame_map = {
            frame.frame_id: frame
            for frame in window
        }

        # If interaction event triggered the alert, prioritize its evidence frames
        if interaction_event is not None:
            return EvidenceReasoner._generate_interaction_alert(
                window, score, video_id, frame_map, interaction_event
            )

        # Original anomaly-score-based evidence selection
        candidates = []

        if score_history:
            for item in score_history:
                frame_id = item["frame_id"]

                if frame_id not in frame_map:
                    continue

                candidates.append({
                    "frame_id": frame_id,
                    "timestamp": item["timestamp"],
                    "score": float(item["score"])
                })

        if not candidates:
            candidates = [
                {
                    "frame_id": frame.frame_id,
                    "timestamp": frame.timestamp,
                    "score": score if frame == window[-1] else 0.0
                }
                for frame in window
            ]

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        selected = []
        MIN_TIME_GAP = 0.25
        MAX_EVIDENCE_FRAMES = 5

        for candidate in candidates:
            if len(selected) >= MAX_EVIDENCE_FRAMES:
                break

            separated = all(
                abs(candidate["timestamp"] - existing["timestamp"])
                >= MIN_TIME_GAP
                for existing in selected
            )

            if separated:
                selected.append(candidate)

        if len(selected) < MAX_EVIDENCE_FRAMES:
            selected_ids = {
                item["frame_id"] for item in selected
            }

            for candidate in candidates:
                if len(selected) >= MAX_EVIDENCE_FRAMES:
                    break

                if candidate["frame_id"] not in selected_ids:
                    selected.append(candidate)
                    selected_ids.add(candidate["frame_id"])

        selected.sort(
            key=lambda item: item["timestamp"]
        )

        evidence_frames = [
            item["frame_id"] for item in selected
        ]

        start_time = selected[0]["timestamp"]
        end_time = selected[-1]["timestamp"]

        active_tracks = set()
        labels_seen = set()

        for frame_id in evidence_frames:
            frame = frame_map[frame_id]

            for detection in frame.detections:
                active_tracks.add(detection.track_id)
                labels_seen.add(detection.label)

        entities_str = (
            ", ".join(sorted(labels_seen))
            if labels_seen
            else "Unclassified entities"
        )

        explanation = (
            f"Anomalous pattern identified "
            f"(Score: {score:.2f}). "
            f"Active entities: [{entities_str}] "
            f"linked to track IDs {sorted(active_tracks)}. "
            f"Evidence selected from the highest-scoring "
            f"observations between {start_time:.1f}s and "
            f"{end_time:.1f}s. "
            f"Observed deviation from the learned baseline."
        )

        return AnomalyAlert(
            event_id=f"evt_{str(uuid.uuid4())[:8]}",
            video_id=video_id,
            start_time=start_time,
            end_time=end_time,
            anomaly_score=score,
            involved_track_ids=sorted(active_tracks),
            explanation=explanation,
            evidence_frames=evidence_frames
        )

    @staticmethod
    def _generate_interaction_alert(
        window: List[FramePayload],
        score: float,
        video_id: str,
        frame_map: dict,
        interaction_event: InteractionEvent
    ) -> AnomalyAlert:
        """
        Generate alert prioritizing interaction event evidence frames.
        """
        # Use interaction event's evidence frames as primary selection
        event_evidence_frames = interaction_event.evidence_frame_ids

        # Filter to only frames that exist in memory window
        available_frames = [
            fid for fid in event_evidence_frames
            if fid in frame_map
        ]

        # If event frames span more than window, add context frames
        # around the interaction (approach, last seen, post-disappearance)
        MAX_EVIDENCE_FRAMES = 7  # Slightly more for interaction events

        if len(available_frames) > MAX_EVIDENCE_FRAMES:
            # Sample evenly across the event timeline
            step = len(available_frames) / MAX_EVIDENCE_FRAMES
            selected_frame_ids = [
                available_frames[int(i * step)]
                for i in range(MAX_EVIDENCE_FRAMES)
            ]
        else:
            selected_frame_ids = available_frames.copy()

        # Add frames around key moments if we have room
        if len(selected_frame_ids) < MAX_EVIDENCE_FRAMES:
            # Add frames around object last seen
            last_seen = interaction_event.object_last_seen_frame
            for offset in [-2, -1, 1, 2]:
                fid = last_seen + offset
                if fid in frame_map and fid not in selected_frame_ids:
                    selected_frame_ids.append(fid)
                    if len(selected_frame_ids) >= MAX_EVIDENCE_FRAMES:
                        break

        # Sort chronologically
        selected_frame_ids.sort()

        # Build evidence frames list with timestamps
        evidence_frames = selected_frame_ids
        start_time = frame_map[evidence_frames[0]].timestamp if evidence_frames else window[0].timestamp
        end_time = frame_map[evidence_frames[-1]].timestamp if evidence_frames else window[-1].timestamp

        # Involved tracks: ONLY person and object from interaction event
        involved_tracks = [
            interaction_event.person_track_id,
            interaction_event.object_track_id
        ]

        # Build explanation from interaction event
        entities_str = interaction_event.object_label
        reasons_str = "; ".join(interaction_event.reasons) if interaction_event.reasons else "Person-object interaction observed"

        explanation = (
            f"Person-object interaction detected "
            f"(Interaction Score: {interaction_event.interaction_score:.2f}). "
            f"Person track {interaction_event.person_track_id} interacted with "
            f"{interaction_event.object_label} (track {interaction_event.object_track_id}). "
            f"{reasons_str}. "
            f"Evidence frames: {evidence_frames}. "
            f"Note: This indicates a potential suspicious interaction; "
            f"occlusion, detector failure, or tracking changes cannot be ruled out."
        )

        return AnomalyAlert(
            event_id=f"evt_{str(uuid.uuid4())[:8]}",
            video_id=video_id,
            start_time=start_time,
            end_time=end_time,
            anomaly_score=score,
            involved_track_ids=involved_tracks,
            explanation=explanation,
            evidence_frames=evidence_frames
        )