"""Event boundaries and actual FFmpeg re-encoding acceptance on known pixels."""

import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
import torch

from video_event_highlights.inference.events import windows, select_events, context_intervals
from video_event_highlights.inference.pipeline import calibrate
from video_event_highlights.video.export import export_clip
from video_event_highlights.video.decoder import decode_clip


class InferenceTests(unittest.TestCase):
    def test_schedule_tail_short_and_invalid(self):
        self.assertEqual(windows(0, 9500, 8000, 1000), [(0,8000),(1000,9000),(1500,9500)])
        self.assertEqual(windows(5000, 6000, 8000, 1000), [(5000,6000)])
        with self.assertRaises(ValueError): windows(1,1,8000,1000)

    def test_nms_per_class_stable_ties_and_empty(self):
        rows = [{"start_ms": t, "end_ms": t+8000, "scores": [.8,.8]} for t in [0,1000,4000]]
        events = select_events(rows,["a","b"],[.5,.5],4000)
        self.assertEqual([(e["class"],e["timestamp_ms"]) for e in events],[("a",4000),("b",4000),("a",8000),("b",8000)])
        self.assertEqual(select_events(rows,["a","b"],[.9,.9],4000),[])

    def test_context_merges_and_clips_to_source(self):
        events = [{"timestamp_ms": 1000},{"timestamp_ms": 21000},{"timestamp_ms": 50000}]
        result = context_intervals(events,52000,10000,10000)
        self.assertEqual(result,[{"start_ms":0,"end_ms":31000,"event_indices":[0,1]},
                                 {"start_ms":40000,"end_ms":52000,"event_indices":[2]}])
        self.assertEqual(context_intervals([],1000,10,10),[])

    def test_calibration_only_passed_labels_and_highest_tie(self):
        y = torch.tensor([[1.,0.],[0.,0.]])
        p = torch.tensor([[.8,.1],[.2,.1]])
        self.assertEqual(calibrate(y,p,[.3,.5,.7]),[.7,.7])

    def test_export_real_boundaries_and_replay(self):
        root=Path(__file__).resolve().parents[1]
        parent=root/".cache/test-inference"; parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            folder=Path(directory); source=folder/"source.mkv"
            with av.open(str(source),"w") as container:
                stream=container.add_stream("ffv1",rate=10)
                stream.width,stream.height,stream.pix_fmt=64,48,"bgr0"
                for i in range(30):
                    rgb=np.zeros((48,64,3),dtype=np.uint8); rgb[:,:,0 if i<10 else 2]=255
                    for packet in stream.encode(av.VideoFrame.from_ndarray(rgb,format="rgb24")): container.mux(packet)
                for packet in stream.encode(): container.mux(packet)
            ffmpeg=root/".tools/ffmpeg/bin/ffmpeg.exe"; ffprobe=root/".tools/ffmpeg/bin/ffprobe.exe"
            for start,end,colour in [(0,500,0),(1500,3000,2)]:
                destination=folder/f"{start}.mp4"
                info=export_clip(source,destination,start,end,ffmpeg,ffprobe)
                self.assertLessEqual(abs(info["duration_ms"]-(end-start)),150)
                frames=decode_clip(destination,0,end-start,info["duration_ms"],count=2,max_error_ms=120).frames
                self.assertGreater(float(frames[:,:,:,colour].mean()),240)
