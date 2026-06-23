import numpy as np
from typing import Dict, Any, List

class SceneSelector:
    """Score, sort, and filter the objects to prevent overload."""

    def __init__(self, semantic_priority: Dict[str, Any], weights: Dict[str, Any], t_min: float, k_min: int, k_max: int):
        self.semantic_priority = semantic_priority
        self.weights = weights
        self.t_min = float(t_min)
        self.k_min = int(k_min)
        self.k_max = int(k_max)

    def _score(self, obj: Dict[str, Any]) -> float:
        proximity    = float(obj.get("proximity",    0.0))
        class_weight = float(obj.get("class_weight", 1.0))
        confidence   = float(obj.get("confidence",   0.5))
        speed_m_s    = obj.get("speed_m_s")  # float | None

        w_dist = float(self.weights.get("dist", 0.55))
        w_sem  = float(self.weights.get("sem",  0.25))
        w_conf = float(self.weights.get("conf", 0.10))
        w_vel  = float(self.weights.get("vel",  0.10))

        # Normalise velocity: 0 m/s → 0.0, vel_max m/s → 1.0.
        # Falls back to 0.0 when tracking is disabled (speed_m_s is None).
        vel_max = float(self.weights.get("vel_max_m_s", 5.0))
        if speed_m_s is not None and vel_max > 0:
            velocity_norm = float(np.clip(float(speed_m_s) / vel_max, 0.0, 1.0))
        else:
            velocity_norm = 0.0

        max_sem = max([1.0] + [float(v) for v in self.semantic_priority.values()])
        semantic_norm = class_weight / max_sem

        denom = max(1e-6, w_dist + w_sem + w_conf + w_vel)
        if proximity==0:
            score=0
        else:
            score = (
                w_dist * proximity
                + w_sem  * semantic_norm
                + w_conf * confidence
                + w_vel  * velocity_norm
            ) / denom
        return float(np.clip(score, 0.0, 1.0))

    def select(self, enriched: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for obj in enriched:
            obj["score"] = self._score(obj)

        enriched.sort(key=lambda o: o["score"], reverse=True)

        selected = [o for o in enriched if o["score"] >= self.t_min]
        selected = [o for o in selected if o.get("bbox_128") is not None and o.get("centroid_128") is not None]

        if len(selected) > self.k_max:
            selected = selected[:self.k_max]
        if len(selected) < self.k_min:
            fallback = [o for o in enriched if o.get("bbox_128") is not None and o.get("centroid_128") is not None]
            selected = fallback[:self.k_min]

        return selected