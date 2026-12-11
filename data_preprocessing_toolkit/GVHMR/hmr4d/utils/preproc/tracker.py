from ultralytics import YOLO
from hmr4d import PROJ_ROOT

import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict

from hmr4d.utils.seq_utils import (
    get_frame_id_list_from_mask,
    linear_interpolate_frame_ids,
    frame_id_to_mask,
    rearrange_by_mask,
)
from hmr4d.utils.video_io_utils import get_video_lwh
from hmr4d.utils.net_utils import moving_average_smooth


class Tracker:
    def __init__(self) -> None:
        # https://docs.ultralytics.com/modes/predict/
        self.yolo = YOLO(PROJ_ROOT / "inputs/checkpoints/yolo/yolov8x.pt")

    def track(self, video_path):
        track_history = []
        cfg = {
            "device": "cuda",
            "conf": 0.5,  # default 0.25, wham 0.5
            "classes": 0,  # human
            "verbose": False,
            "stream": True,
        }
        results = self.yolo.track(video_path, **cfg)
        # frame-by-frame tracking
        track_history = []
        for result in tqdm(results, total=get_video_lwh(video_path)[0], desc="YoloV8 Tracking"):
            if result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()  # (N)
                bbx_xyxy = result.boxes.xyxy.cpu().numpy()  # (N, 4)
                result_frame = [{"id": track_ids[i], "bbx_xyxy": bbx_xyxy[i]} for i in range(len(track_ids))]
            else:
                result_frame = []
            track_history.append(result_frame)

        return track_history

    @staticmethod
    def sort_track_length(track_history, video_path):
        """This handles the track history from YOLO tracker."""
        id_to_frame_ids = defaultdict(list)
        id_to_bbx_xyxys = defaultdict(list)
        # parse to {det_id : [frame_id]}
        for frame_id, frame in enumerate(track_history):
            for det in frame:
                id_to_frame_ids[det["id"]].append(frame_id)
                id_to_bbx_xyxys[det["id"]].append(det["bbx_xyxy"])
        for k, v in id_to_bbx_xyxys.items():
            id_to_bbx_xyxys[k] = np.array(v)

        # Sort by length of each track (max to min)
        id_length = {k: len(v) for k, v in id_to_frame_ids.items()}
        id2length = dict(sorted(id_length.items(), key=lambda item: item[1], reverse=True))

        # Sort by area sum (max to min)
        id_area_sum = {}
        l, w, h = get_video_lwh(video_path)
        for k, v in id_to_bbx_xyxys.items():
            bbx_wh = v[:, 2:] - v[:, :2]
            id_area_sum[k] = (bbx_wh[:, 0] * bbx_wh[:, 1] / w / h).sum()
        id2area_sum = dict(sorted(id_area_sum.items(), key=lambda item: item[1], reverse=True))
        id_sorted = list(id2area_sum.keys())

        return id_to_frame_ids, id_to_bbx_xyxys, id_sorted

    def get_one_track(self, video_path):
        # track
        track_history = self.track(video_path)

        # parse track_history & use top1 track
        id_to_frame_ids, id_to_bbx_xyxys, id_sorted = self.sort_track_length(track_history, video_path)
        track_id = id_sorted[0]
        frame_ids = torch.tensor(id_to_frame_ids[track_id])  # (N,)
        bbx_xyxys = torch.tensor(id_to_bbx_xyxys[track_id])  # (N, 4)

        # interpolate missing frames
        mask = frame_id_to_mask(frame_ids, get_video_lwh(video_path)[0])
        bbx_xyxy_one_track = rearrange_by_mask(bbx_xyxys, mask)  # (F, 4), missing filled with 0
        missing_frame_id_list = get_frame_id_list_from_mask(~mask)  # list of list
        bbx_xyxy_one_track = linear_interpolate_frame_ids(bbx_xyxy_one_track, missing_frame_id_list)
        assert (bbx_xyxy_one_track.sum(1) != 0).all()

        bbx_xyxy_one_track = moving_average_smooth(bbx_xyxy_one_track, window_size=5, dim=0)
        bbx_xyxy_one_track = moving_average_smooth(bbx_xyxy_one_track, window_size=5, dim=0)

        return bbx_xyxy_one_track

    def get_valid_segments(self, video_path, min_track_len=120, max_lost_frames=5, max_jump_ratio=0.4, trim_edges=5):
        track_history = self.track(video_path)
        id_to_frame_ids, id_to_bbx_xyxys, id_sorted = self.sort_track_length(track_history, video_path)
        
        if not id_sorted: return []
        
        # 1. Lock onto a single primary subject
        track_id = id_sorted[0] 
        f_ids = id_to_frame_ids[track_id]
        boxes = id_to_bbx_xyxys[track_id]
        
        l, w, h = get_video_lwh(video_path)
        img_diagonal = np.sqrt(w**2 + h**2)
        valid_segments = []
        cur_seg_fids, cur_seg_boxes = [f_ids[0]], [boxes[0]]

        # 2. Detect trajectory breaks
        for i in range(1, len(f_ids)):
            f_prev, f_curr = f_ids[i-1], f_ids[i]
            b_prev, b_curr = boxes[i-1], boxes[i]

            gap = f_curr - f_prev
            c_prev = ((b_prev[0] + b_prev[2])/2, (b_prev[1] + b_prev[3])/2)
            c_curr = ((b_curr[0] + b_curr[2])/2, (b_curr[1] + b_curr[3])/2)
            dist = np.sqrt((c_curr[0]-c_prev[0])**2 + (c_curr[1]-c_prev[1])**2)
            
            if gap > max_lost_frames or (dist / img_diagonal) > max_jump_ratio:
                valid_segments.append({"f_ids": cur_seg_fids, "boxes": cur_seg_boxes})
                cur_seg_fids, cur_seg_boxes = [], []

            cur_seg_fids.append(f_curr)
            cur_seg_boxes.append(b_curr)
        if cur_seg_fids: valid_segments.append({"f_ids": cur_seg_fids, "boxes": cur_seg_boxes})

        final_clean_segments = []
        
        # 3. Trim and interpolate
        for seg in valid_segments:
            s_fids, s_boxes = seg["f_ids"], seg["boxes"]
            if len(s_fids) > 2 * trim_edges:
                s_fids = s_fids[trim_edges:-trim_edges]
                s_boxes = s_boxes[trim_edges:-trim_edges]
                
                t_len = s_fids[-1] - s_fids[0] + 1
                if t_len >= min_track_len:
                    f_ids_tensor, boxes_tensor = torch.tensor(s_fids), torch.tensor(s_boxes)
                    mask = frame_id_to_mask(f_ids_tensor - f_ids_tensor[0], t_len)
                    
                    boxes_padded = rearrange_by_mask(boxes_tensor, mask)
                    missing = get_frame_id_list_from_mask(~mask)
                    boxes_interp = linear_interpolate_frame_ids(boxes_padded, missing)
                    boxes_smooth = moving_average_smooth(moving_average_smooth(boxes_interp, window_size=5, dim=0), window_size=5, dim=0)

                    final_clean_segments.append({
                        "start": int(s_fids[0]), "end": int(s_fids[-1]), 
                        "len": t_len, "bbx_xyxy": boxes_smooth
                    })
        return final_clean_segments