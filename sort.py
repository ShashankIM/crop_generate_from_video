# sort.py
# Minimal SORT (MIT license, adapted). Needs: numpy, filterpy, (scipy optional).
import numpy as np
from filterpy.kalman import KalmanFilter

def _iou(a, b):
    xx1 = np.maximum(a[0], b[0]); yy1 = np.maximum(a[1], b[1])
    xx2 = np.minimum(a[2], b[2]); yy2 = np.minimum(a[3], b[3])
    w = np.maximum(0., xx2 - xx1); h = np.maximum(0., yy2 - yy1)
    inter = w * h
    areaA = (a[2]-a[0])*(a[3]-a[1]); areaB = (b[2]-b[0])*(b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

def _to_z(bbox):
    w = bbox[2] - bbox[0]; h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.; y = bbox[1] + h/2.
    s = w * h; r = w / (h + 1e-6)
    return np.array([x, y, s, r]).reshape((4,1))

def _to_bbox(x, score=None):
    w = np.sqrt(x[2] * x[3]); h = x[2] / (w + 1e-6)
    x1 = x[0] - w/2.; y1 = x[1] - h/2.; x2 = x[0] + w/2.; y2 = x[1] + h/2.
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1,4))
    return np.array([x1, y1, x2, y2, score]).reshape((1,5))

class _KBT:
    count = 0
    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1,0,0,0,1,0,0],
                              [0,1,0,0,0,1,0],
                              [0,0,1,0,0,0,1],
                              [0,0,0,1,0,0,0],
                              [0,0,0,0,1,0,0],
                              [0,0,0,0,0,1,0],
                              [0,0,0,0,0,0,1]])
        self.kf.H = np.array([[1,0,0,0,0,0,0],
                              [0,1,0,0,0,0,0],
                              [0,0,1,0,0,0,0],
                              [0,0,0,1,0,0,0]])
        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        self.kf.x[:4] = _to_z(bbox)
        self.time_since_update = 0
        self.id = _KBT.count; _KBT.count += 1
        self.history = []; self.hits = 0; self.hit_streak = 0; self.age = 0

    def update(self, bbox):
        self.time_since_update = 0; self.history = []
        self.hits += 1; self.hit_streak += 1
        self.kf.update(_to_z(bbox))

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict(); self.age += 1
        if self.time_since_update > 0: self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self):
        return _to_bbox(self.kf.x)

def _assign(cost_matrix):
    try:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))
    except Exception:
        # greedy fallback
        m = []
        cm = cost_matrix.copy()
        while cm.size and np.isfinite(cm).any():
            i, j = np.unravel_index(np.argmin(cm), cm.shape)
            if not np.isfinite(cm[i, j]): break
            m.append((i, j)); cm[i, :] = np.inf; cm[:, j] = np.inf
        return np.array(m)

def _associate(dets, trks, iou_thr=0.3):
    if len(trks) == 0:
        return np.empty((0,2), dtype=int), np.arange(len(dets)), np.empty((0), dtype=int)
    iouM = np.zeros((len(dets), len(trks)), dtype=np.float32)
    for d, det in enumerate(dets):
        for t, trk in enumerate(trks):
            iouM[d, t] = _iou(det, trk)
    matches = _assign(1 - iouM)
    unmatched_dets = []
    for d in range(len(dets)):
        if matches.size == 0 or d not in matches[:,0]:
            unmatched_dets.append(d)
    unmatched_trks = []
    for t in range(len(trks)):
        if matches.size == 0 or t not in matches[:,1]:
            unmatched_trks.append(t)
    good = []
    for m in matches:
        if iouM[m[0], m[1]] < iou_thr:
            unmatched_dets.append(m[0]); unmatched_trks.append(m[1])
        else:
            good.append(m.reshape(1,2))
    if len(good) == 0:
        good = np.empty((0,2), dtype=int)
    else:
        good = np.concatenate(good, axis=0)
    return good, np.array(unmatched_dets), np.array(unmatched_trks)

class Sort:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age; self.min_hits = min_hits; self.iou_threshold = iou_threshold
        self.trackers = []; self.frame_count = 0

    def update(self, dets=np.empty((0,5))):
        """
        dets: array Nx5 -> [x1,y1,x2,y2,score]
        returns: Mx5 -> [x1,y1,x2,y2,track_id]
        """
        self.frame_count += 1

        # predict
        trks = np.zeros((len(self.trackers), 5))
        to_del = []; ret = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t, :4] = pos; trks[t, 4] = 0
            if np.any(np.isnan(pos)): to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del): self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = _associate(dets, trks, self.iou_threshold)

        # update matched
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])

        # new trackers for unmatched detections
        for i in unmatched_dets:
            self.trackers.append(_KBT(dets[i, :4]))

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            # output only confirmed or in initial warmup
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))
