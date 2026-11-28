"""
Person-Object Interaction Analyzer for NEMESIS-X
Detects potential suspicious interactions between persons and objects.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple
from enum import Enum
import numpy as np

from app.schemas import FramePayload, DetectedObject


class InteractionState(Enum):
    OBSERVED = "observed"
    APPROACHING = "approaching"
    NEAR_OBJECT = "near_object"
    OBJECT_MISSING = "object_missing"
    PERSON_MOVING_AWAY = "person_moving_away"
    POTENTIAL_INTERACTION = "potential_interaction"


class DisappearanceStatus(Enum):
    CONFIRMED = "confirmed"
    UNVERIFIED = "unverified"
    NOT_MISSING = "not_missing"


# Configurable object labels for interaction analysis
DEFAULT_OBJECT_LABELS = frozenset([
    "handbag", "backpack", "suitcase", "cell phone", "laptop"
])

# Configurable thresholds (normalized coordinates)
PROXIMITY_THRESHOLD = 0.08  # Center distance below this = near object
APPROACH_THRESHOLD = 0.15   # Distance decrease per frame for approaching
MISSING_FRAMES_THRESHOLD = 3  # Consecutive processed frames without object
MOVE_AWAY_THRESHOLD = 0.05  # Minimum displacement to consider "moving away"
MOVE_AWAY_FRAMES = 5        # Frames to observe movement away


@dataclass
class TrackObservation:
    """Single observation of a track"""
    frame_id: int
    timestamp: float
    bbox: Tuple[float, float, float, float]
    label: str
    center: Tuple[float, float]


@dataclass
class InteractionCandidate:
    """A person-object pair being tracked for interaction"""
    person_track_id: int
    object_track_id: int
    object_label: str

    # Observation history
    person_observations: List[TrackObservation] = field(default_factory=list)
    object_observations: List[TrackObservation] = field(default_factory=list)

    # State tracking
    state: InteractionState = InteractionState.OBSERVED
    min_distance: float = 1.0
    min_distance_frame: int = -1

    # Disappearance tracking
    object_last_seen_frame: int = -1
    object_last_seen_time: float = -1.0
    consecutive_missing_frames: int = 0
    disappearance_status: DisappearanceStatus = DisappearanceStatus.NOT_MISSING

    # Movement away tracking
    person_moved_away: bool = False
    move_away_start_frame: int = -1

    # Evidence
    evidence_frame_ids: List[int] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    # ID switch detection
    person_id_switched: bool = False
    object_id_switched: bool = False


@dataclass
class InteractionEvent:
    """Structured interaction event output"""
    event_type: str = "person_object_interaction"
    person_track_id: int = -1
    object_track_id: int = -1
    object_label: str = ""
    start_frame: int = -1
    end_frame: int = -1
    start_time: float = -1.0
    end_time: float = -1.0
    minimum_distance: float = 1.0
    object_last_seen_frame: int = -1
    object_last_seen_time: float = -1.0
    object_missing_frames: int = 0
    person_moved_away: bool = False
    disappearance_verified: bool = False
    evidence_frame_ids: List[int] = field(default_factory=list)
    interaction_score: float = 0.0
    evidence_status: str = "potential"
    reasons: List[str] = field(default_factory=list)


class InteractionAnalyzer:
    """
    Analyzes person-object interactions in video frames.
    Maintains per-session state for tracking interactions over time.
    """

    def __init__(
        self,
        object_labels: Optional[Set[str]] = None,
        proximity_threshold: float = PROXIMITY_THRESHOLD,
        approach_threshold: float = APPROACH_THRESHOLD,
        missing_frames_threshold: int = MISSING_FRAMES_THRESHOLD,
        move_away_threshold: float = MOVE_AWAY_THRESHOLD,
        move_away_frames: int = MOVE_AWAY_FRAMES,
        max_history: int = 100
    ):
        self.object_labels = object_labels or DEFAULT_OBJECT_LABELS
        self.proximity_threshold = proximity_threshold
        self.approach_threshold = approach_threshold
        self.missing_frames_threshold = missing_frames_threshold
        self.move_away_threshold = move_away_threshold
        self.move_away_frames = move_away_frames
        self.max_history = max_history

        # Active interaction candidates per session
        self.candidates: Dict[Tuple[int, int], InteractionCandidate] = {}

        # Track ID -> last seen frame (for ID switch detection)
        self.track_last_frame: Dict[int, int] = {}

        # Emitted events to avoid duplicates
        self.emitted_events: Set[Tuple[int, int]] = set()

        # Frame counter for this session
        self.frame_counter = 0

    def _normalize_label(self, label: str) -> str:
        """Normalize label for comparison"""
        return label.strip().lower()

    def _is_person(self, label: str) -> bool:
        return self._normalize_label(label) == "person"

    def _is_object_of_interest(self, label: str) -> bool:
        return self._normalize_label(label) in self.object_labels

    def _bbox_center(self, bbox: List[float]) -> Tuple[float, float]:
        """Calculate center of normalized bbox"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _center_distance(self, center1: Tuple[float, float], center2: Tuple[float, float]) -> float:
        """Euclidean distance between normalized centers"""
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)

    def _min_box_distance(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Minimum distance between two boxes (0 if overlapping)"""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        dx = max(0, max(x1_min, x2_min) - min(x1_max, x2_max))
        dy = max(0, max(y1_min, y2_min) - min(y1_max, y2_max))

        return np.sqrt(dx**2 + dy**2)

    def _update_candidate_state(self, candidate: InteractionCandidate, frame_id: int, timestamp: float):
        """Update the interaction state machine for a candidate"""
        if not candidate.person_observations or not candidate.object_observations:
            return

        latest_person = candidate.person_observations[-1]
        latest_object = candidate.object_observations[-1]

        distance = self._center_distance(latest_person.center, latest_object.center)
        candidate.min_distance = min(candidate.min_distance, distance)
        if distance == candidate.min_distance:
            candidate.min_distance_frame = frame_id

        # State transitions
        if candidate.state == InteractionState.OBSERVED:
            # Check if approaching
            if len(candidate.person_observations) >= 3:
                prev_distances = []
                for i in range(-3, 0):
                    if abs(i) <= len(candidate.person_observations) and abs(i) <= len(candidate.object_observations):
                        p_obs = candidate.person_observations[i]
                        o_obs = candidate.object_observations[i]
                        prev_distances.append(self._center_distance(p_obs.center, o_obs.center))

                if len(prev_distances) >= 2:
                    # Check if distance is decreasing
                    decreasing = all(prev_distances[i] > prev_distances[i+1] for i in range(len(prev_distances)-1))
                    avg_decrease = (prev_distances[0] - prev_distances[-1]) / len(prev_distances)

                    if decreasing and avg_decrease > self.approach_threshold / 3:
                        candidate.state = InteractionState.APPROACHING
                        candidate.reasons.append("Person approached the object")

        if candidate.state in [InteractionState.OBSERVED, InteractionState.APPROACHING]:
            if distance < self.proximity_threshold:
                candidate.state = InteractionState.NEAR_OBJECT
                if "Person was observed near the object" not in candidate.reasons:
                    candidate.reasons.append("Person was observed near the object")

        if candidate.state == InteractionState.NEAR_OBJECT:
            # Object missing detection happens in process_frame
            pass

        if candidate.state == InteractionState.OBJECT_MISSING:
            # Check if person moves away
            if len(candidate.person_observations) >= self.move_away_frames:
                recent = candidate.person_observations[-self.move_away_frames:]
                first = recent[0]
                last = recent[-1]
                displacement = self._center_distance(first.center, last.center)

                if displacement > self.move_away_threshold:
                    candidate.person_moved_away = True
                    candidate.move_away_start_frame = recent[0].frame_id
                    candidate.state = InteractionState.PERSON_MOVING_AWAY
                    candidate.reasons.append("Person subsequently moved away")

        if candidate.state in [InteractionState.OBJECT_MISSING, InteractionState.PERSON_MOVING_AWAY]:
            # Check if we have enough evidence for potential interaction
            has_proximity = candidate.min_distance < self.proximity_threshold
            has_disappearance = candidate.disappearance_status == DisappearanceStatus.CONFIRMED

            if has_proximity and has_disappearance:
                candidate.state = InteractionState.POTENTIAL_INTERACTION
                if candidate.person_moved_away:
                    candidate.reasons.append("Full interaction sequence observed: approach, proximity, object disappearance, person moves away")
                else:
                    candidate.reasons.append("Person-object interaction with object disappearance observed")

    def _check_object_disappearance(self, candidate: InteractionCandidate, frame_id: int, processed_frame_ids: List[int]):
        """Check if object has disappeared for consecutive processed frames"""
        if candidate.object_last_seen_frame < 0:
            return

        # Count consecutive processed frames since last seen
        last_seen_idx = processed_frame_ids.index(candidate.object_last_seen_frame) if candidate.object_last_seen_frame in processed_frame_ids else -1
        current_idx = processed_frame_ids.index(frame_id) if frame_id in processed_frame_ids else len(processed_frame_ids) - 1

        if last_seen_idx >= 0:
            missing_count = current_idx - last_seen_idx
            candidate.consecutive_missing_frames = missing_count

            if missing_count >= self.missing_frames_threshold:
                if candidate.disappearance_status != DisappearanceStatus.CONFIRMED:
                    candidate.disappearance_status = DisappearanceStatus.CONFIRMED
                    candidate.reasons.append(f"Object was not detected in {missing_count} subsequent processed frames")
                    candidate.state = InteractionState.OBJECT_MISSING

    def process_frame(self, frame: FramePayload, processed_frame_ids: List[int]) -> List[InteractionEvent]:
        """
        Process a frame and return any completed interaction events.
        """
        self.frame_counter += 1
        events = []

        # Separate persons and objects
        persons: Dict[int, DetectedObject] = {}
        objects: Dict[int, DetectedObject] = {}

        for det in frame.detections:
            norm_label = self._normalize_label(det.label)
            if norm_label == "person":
                persons[det.track_id] = det
            elif norm_label in self.object_labels:
                objects[det.track_id] = det

        # Update existing candidates - first handle pairs where both person and object are present
        active_pairs = set()

        for person_id, person_det in persons.items():
            for object_id, object_det in objects.items():
                pair_key = (person_id, object_id)
                active_pairs.add(pair_key)

                # Get or create candidate
                if pair_key not in self.candidates:
                    self.candidates[pair_key] = InteractionCandidate(
                        person_track_id=person_id,
                        object_track_id=object_id,
                        object_label=object_det.label
                    )

                candidate = self.candidates[pair_key]

                # Check for ID switches
                if person_id in self.track_last_frame:
                    if self.track_last_frame[person_id] != frame.frame_id - 1:
                        candidate.person_id_switched = True
                if object_id in self.track_last_frame:
                    if self.track_last_frame[object_id] != frame.frame_id - 1:
                        candidate.object_id_switched = True

                self.track_last_frame[person_id] = frame.frame_id
                self.track_last_frame[object_id] = frame.frame_id

                # Add observations
                person_center = self._bbox_center(person_det.bbox)
                object_center = self._bbox_center(object_det.bbox)

                candidate.person_observations.append(TrackObservation(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    bbox=tuple(person_det.bbox),
                    label=person_det.label,
                    center=person_center
                ))
                candidate.object_observations.append(TrackObservation(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    bbox=tuple(object_det.bbox),
                    label=object_det.label,
                    center=object_center
                ))

                # Trim history
                if len(candidate.person_observations) > self.max_history:
                    candidate.person_observations = candidate.person_observations[-self.max_history:]
                if len(candidate.object_observations) > self.max_history:
                    candidate.object_observations = candidate.object_observations[-self.max_history:]

                # Update object last seen
                candidate.object_last_seen_frame = frame.frame_id
                candidate.object_last_seen_time = frame.timestamp
                candidate.consecutive_missing_frames = 0
                candidate.disappearance_status = DisappearanceStatus.NOT_MISSING

                # Add to evidence frames
                if frame.frame_id not in candidate.evidence_frame_ids:
                    candidate.evidence_frame_ids.append(frame.frame_id)

                # Update state machine
                self._update_candidate_state(candidate, frame.frame_id, frame.timestamp)

                # Check if event should be emitted
                if (candidate.state == InteractionState.POTENTIAL_INTERACTION
                    and pair_key not in self.emitted_events):
                    event = self._create_event(candidate)
                    events.append(event)
                    self.emitted_events.add(pair_key)

        # Also update candidates where person is present but object is missing
        # (continue tracking person movement after object disappearance)
        for pair_key, candidate in list(self.candidates.items()):
            person_id, object_id = pair_key
            if person_id in persons and object_id not in objects:
                # Person is still tracked, object is missing
                # Add person observation to continue tracking movement
                person_det = persons[person_id]
                person_center = self._bbox_center(person_det.bbox)

                candidate.person_observations.append(TrackObservation(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    bbox=tuple(person_det.bbox),
                    label=person_det.label,
                    center=person_center
                ))

                # Trim history
                if len(candidate.person_observations) > self.max_history:
                    candidate.person_observations = candidate.person_observations[-self.max_history:]

                # Add to evidence frames
                if frame.frame_id not in candidate.evidence_frame_ids:
                    candidate.evidence_frame_ids.append(frame.frame_id)

                # Update state machine (will check for move away)
                self._update_candidate_state(candidate, frame.frame_id, frame.timestamp)

                # Check if event should be emitted
                if (candidate.state == InteractionState.POTENTIAL_INTERACTION
                    and pair_key not in self.emitted_events):
                    event = self._create_event(candidate)
                    events.append(event)
                    self.emitted_events.add(pair_key)

        # Check for object disappearance in candidates not currently observed
        for pair_key, candidate in list(self.candidates.items()):
            if pair_key not in active_pairs:
                # Person or object not in current frame
                if candidate.object_last_seen_frame > 0:
                    self._check_object_disappearance(candidate, frame.frame_id, processed_frame_ids)

                    # Update state if object missing confirmed
                    if (candidate.disappearance_status == DisappearanceStatus.CONFIRMED
                        and candidate.state == InteractionState.NEAR_OBJECT):
                        candidate.state = InteractionState.OBJECT_MISSING
                        # Re-evaluate for event emission
                        if (candidate.state == InteractionState.OBJECT_MISSING
                            and pair_key not in self.emitted_events
                            and candidate.min_distance < self.proximity_threshold):
                            event = self._create_event(candidate)
                            events.append(event)
                            self.emitted_events.add(pair_key)

        # Clean up old candidates
        self._cleanup_old_candidates(frame.frame_id)

        return events

    def _create_event(self, candidate: InteractionCandidate) -> InteractionEvent:
        """Create an InteractionEvent from a candidate"""
        start_frame = candidate.person_observations[0].frame_id if candidate.person_observations else -1
        end_frame = candidate.person_observations[-1].frame_id if candidate.person_observations else -1
        start_time = candidate.person_observations[0].timestamp if candidate.person_observations else -1.0
        end_time = candidate.person_observations[-1].timestamp if candidate.person_observations else -1.0

        # Calculate interaction score based on evidence
        score = 0.0
        if candidate.min_distance < self.proximity_threshold:
            score += 0.3
        if candidate.disappearance_status == DisappearanceStatus.CONFIRMED:
            score += 0.4
        if candidate.person_moved_away:
            score += 0.2
        if candidate.person_id_switched or candidate.object_id_switched:
            score -= 0.1
        score = max(0.0, min(1.0, score))

        evidence_status = "potential"
        if candidate.disappearance_status == DisappearanceStatus.UNVERIFIED:
            evidence_status = "unverified"
        elif candidate.disappearance_status == DisappearanceStatus.NOT_MISSING:
            evidence_status = "no_disappearance"

        return InteractionEvent(
            person_track_id=candidate.person_track_id,
            object_track_id=candidate.object_track_id,
            object_label=candidate.object_label,
            start_frame=start_frame,
            end_frame=end_frame,
            start_time=start_time,
            end_time=end_time,
            minimum_distance=candidate.min_distance,
            object_last_seen_frame=candidate.object_last_seen_frame,
            object_last_seen_time=candidate.object_last_seen_time,
            object_missing_frames=candidate.consecutive_missing_frames,
            person_moved_away=candidate.person_moved_away,
            disappearance_verified=candidate.disappearance_status == DisappearanceStatus.CONFIRMED,
            evidence_frame_ids=candidate.evidence_frame_ids.copy(),
            interaction_score=score,
            evidence_status=evidence_status,
            reasons=candidate.reasons.copy()
        )

    def _cleanup_old_candidates(self, current_frame_id: int):
        """Remove candidates that haven't been updated recently"""
        to_remove = []
        for pair_key, candidate in self.candidates.items():
            if candidate.person_observations:
                last_frame = candidate.person_observations[-1].frame_id
                if current_frame_id - last_frame > self.max_history:
                    to_remove.append(pair_key)
            elif candidate.object_observations:
                last_frame = candidate.object_observations[-1].frame_id
                if current_frame_id - last_frame > self.max_history:
                    to_remove.append(pair_key)

        for key in to_remove:
            del self.candidates[key]

    def reset(self):
        """Reset the analyzer for a new video session"""
        self.candidates.clear()
        self.track_last_frame.clear()
        self.emitted_events.clear()
        self.frame_counter = 0

    def get_active_candidates(self) -> List[InteractionCandidate]:
        """Get current active candidates for debugging"""
        return list(self.candidates.values())


# Global analyzer instance per video session
_analyzers: Dict[str, InteractionAnalyzer] = {}


def get_interaction_analyzer(video_id: str) -> InteractionAnalyzer:
    """Get or create an interaction analyzer for a video session"""
    if video_id not in _analyzers:
        _analyzers[video_id] = InteractionAnalyzer()
    return _analyzers[video_id]


def reset_interaction_analyzer(video_id: str):
    """Reset the interaction analyzer for a video session"""
    if video_id in _analyzers:
        _analyzers[video_id].reset()
        del _analyzers[video_id]


def analyze_interactions(
    video_id: str,
    frame: FramePayload,
    processed_frame_ids: List[int]
) -> List[InteractionEvent]:
    """
    Main entry point for interaction analysis.
    Returns any new interaction events detected in this frame.
    """
    analyzer = get_interaction_analyzer(video_id)
    return analyzer.process_frame(frame, processed_frame_ids)