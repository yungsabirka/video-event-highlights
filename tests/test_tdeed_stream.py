"""CPU coverage, tail, resume and timestamp tests for the H10 video adapter."""
from fractions import Fraction
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import av
import numpy as np
import torch

from video_event_highlights.inference.tdeed import ClipStream, OverlapScores, clip_starts, sample_count, sampled_rgb, shifted_probabilities
from video_event_highlights.video.decoder import DecodeError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_sai_tdeed_development as development


def record(start, count):
    indices = np.arange(max(0, start), min(count, start+100))
    probabilities = np.zeros((100, 18))
    probabilities[:, 0] = 1
    return {"start": start, "indices": indices, "actual_ms": indices*480.+3,
            "probabilities": probabilities, "displacement": np.zeros(100)}


class StreamTests(unittest.TestCase):
    def test_schedules_cover_every_sample_including_short_and_off_grid_tail(self):
        for count in list(range(1, 250)) + [1001, 6127]:
            aggregate = OverlapScores(count)
            for start in clip_starts(count):
                aggregate.add(record(start, count))
            values = aggregate.finish()
            self.assertTrue(np.all(aggregate.support > 0))
            self.assertLessEqual(int(aggregate.support.max()), 2)
            self.assertTrue(np.array_equal(values[:, 0], np.ones(count)))
        self.assertEqual(sample_count(480.001), 2)
        self.assertEqual(clip_starts(96), [-5, 45])

    def test_displacement_matches_interior_and_padding_cannot_invent_goal(self):
        probabilities = np.zeros((100, 18)); probabilities[:, 0] = 1
        probabilities[0] = 0; probabilities[0, 3] = 1
        displacement = np.zeros(100); displacement[0] = -10
        shifted = shifted_probabilities(probabilities, displacement, -5, 80)
        self.assertEqual(shifted[:, 3].max(), 0)
        probabilities[10] = 0; probabilities[10, 3] = .7; probabilities[10, 0] = .3
        displacement[10] = 3
        self.assertEqual(shifted_probabilities(probabilities, displacement, 0, 200)[7, 3], .7)

    def test_support_is_not_number_of_scattered_votes(self):
        item = record(0, 100)
        item["displacement"][:] = np.arange(100)-10
        aggregate = OverlapScores(100); aggregate.add(item)
        scores = aggregate.finish()
        self.assertTrue(np.all(aggregate.support == 1))
        self.assertEqual(scores[10, 0], 1)
        self.assertEqual(scores[11, 0], 0)

    def test_overlap_timestamp_disagreement_and_missing_coverage_rejected(self):
        aggregate = OverlapScores(150); aggregate.add(record(-5, 150))
        with self.assertRaises(ValueError): aggregate.finish()
        item = record(45, 150); item["actual_ms"][0] += 1
        with self.assertRaisesRegex(ValueError, "disagree"): aggregate.add(item)

    def test_stream_retains_at_most_100_frames_and_resume_preserves_global_grid(self):
        def samples(path, count, first=0, **kwargs):
            for i in range(first, count):
                yield i, i*480.+3, np.full((224,398,3), i%256, dtype=np.uint8)
        def read(first):
            with patch("video_event_highlights.inference.tdeed.sampled_rgb", samples):
                with ClipStream("unused", 146*480, first_clip=first) as stream:
                    output=[]
                    for number, item in stream:
                        output.append((number,item["start"],item["actual_ms"].copy(),item["pixels"].copy()))
                    self.assertLessEqual(stream.stats["peak_retained_frames"], 100)
                    return output
        full, resumed = read(0), read(1)
        self.assertEqual([x[0] for x in full], [0,1,2])
        for a,b in zip(full[1:],resumed):
            self.assertEqual(a[:2],b[:2]);self.assertTrue(np.array_equal(a[2],b[2]));self.assertTrue(np.array_equal(a[3],b[3]))
        self.assertFalse(full[0][3][:5].any())
        self.assertFalse(full[-1][3][51:].any())

    def test_real_pyav_pts_sampler_and_seek_resume_agree(self):
        scratch=ROOT/".cache/test-tdeed-stream";scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path=Path(directory)/"fixture.mkv"
            with av.open(str(path), "w") as container:
                stream=container.add_stream("ffv1",rate=25);stream.width=32;stream.height=24;stream.pix_fmt="bgr0"
                for index in range(80):
                    frame=av.VideoFrame.from_ndarray(np.full((24,32,3), index, dtype=np.uint8),format="rgb24")
                    frame.pts=index;frame.time_base=Fraction(1,25)
                    for packet in stream.encode(frame):container.mux(packet)
                for packet in stream.encode():container.mux(packet)
            full=list(sampled_rgb(path,7,size=(32,24)))
            resumed=list(sampled_rgb(path,7,first=3,size=(32,24)))
            self.assertEqual([x[0] for x in full], list(range(7)))
            for a,b in zip(full[3:],resumed):
                self.assertEqual(a[:2],b[:2]);self.assertTrue(np.array_equal(a[2],b[2]))
            self.assertEqual([x[1] for x in full], [i*480 for i in range(7)])
            self.assertEqual([int(x[2][0,0,0]) for x in full], [i*12 for i in range(7)])
            with self.assertRaises(DecodeError):list(sampled_rgb(path,20,size=(32,24)))


class DevelopmentTests(unittest.TestCase):
    def test_lomo_threshold_does_not_use_heldout_match_truth(self):
        rows=[{"video_path":f"video-{i}","match_id":f"match-{i}"} for i in range(6)]
        truth={r["video_path"]:[1000] for r in rows}
        predictions=[{"class":"Goal","video":r["video_path"],"timestamp_ms":1000.,"score":.8} for r in rows]
        plan={"rows":{"assessment":rows},"truth":{"assessment":truth,"calibration":{"cal":[1000]}},"deltas":[1,2,3,4,5]}
        cal=[{"class":"Goal","video":"cal","timestamp_ms":1000.,"score":.8}]
        with patch.object(development,"candidates",side_effect=lambda p,s: cal if s=="calibration" else predictions):
            first=development.compare(plan)
            self.assertEqual(first["video_only"]["totals"]["max_1_fp_per_match"],{"tp":6,"fp":0,"fn":0})
            plan["truth"]["assessment"]["video-0"]=[100000]
            changed=development.compare(plan)
            self.assertEqual(first["video_only"]["folds"]["match-0"]["max_1_fp_per_match"]["threshold"],
                             changed["video_only"]["folds"]["match-0"]["max_1_fp_per_match"]["threshold"])
            self.assertEqual(first["calibration_transfer"]["max_1_fp_per_match"]["threshold"],
                             changed["calibration_transfer"]["max_1_fp_per_match"]["threshold"])

    def test_clip_checkpoints_resume_without_repeating_completed_predictions(self):
        scratch=ROOT/".cache/test-tdeed-stream";scratch.mkdir(parents=True,exist_ok=True)
        development.runner.torch=torch
        row={"video_path":"fixture.mkv","samples":146,"clips":3,"duration_ms":146*480}
        plan={"rows":{"calibration":[row]},"dataset_root":"unused"}
        def samples(path,count,first=0,**kwargs):
            for i in range(first,count):yield i,i*480.,np.zeros((224,398,3),dtype=np.uint8)
        def predictions(model,pixels):
            p=torch.zeros(100,18);p[:,0]=1;return p,torch.zeros(100)
        class Guard:
            calls=0
            pause=False
            def check(self,boundary=False):
                if boundary:
                    self.calls+=1
                    if self.pause and self.calls>1:raise development.runner.StopRun("test pause")
            def cache_write(self,path,value):development.runner.atomic_bytes(path,development.runner.tensor_bytes(value))
        with tempfile.TemporaryDirectory(dir=scratch) as folder,patch.object(development,"WORK",Path(folder)), \
             patch("video_event_highlights.inference.tdeed.sampled_rgb",samples), \
             patch.object(development,"predict",side_effect=predictions) as predict, \
             patch.object(development.torch.cuda,"synchronize"),patch.object(development.probe,"gpu_snapshot",return_value={}):
            guard=Guard();guard.pause=True
            with self.assertRaises(development.runner.StopRun):development.half(None,plan,"calibration",0,guard,"identity")
            self.assertEqual(predict.call_count,1)
            path=development.half(None,plan,"calibration",0,Guard(),"identity")
            self.assertEqual(predict.call_count,3)
            saved=development.runner.load_tensor(path)
            self.assertTrue(torch.all(saved["support"]>0))
            self.assertTrue(torch.all(saved["scores"][:,0]==1))
            development.half(None,plan,"calibration",0,Guard(),"identity")
            self.assertEqual(predict.call_count,3)


if __name__ == "__main__": unittest.main()
