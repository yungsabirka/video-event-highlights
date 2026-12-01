"""Native recipe scheduling, two-path temporal order and video cache guards."""

import tempfile
import unittest
from pathlib import Path
import tomllib

import numpy as np
import torch

from video_event_highlights.features.video_models import pack_pathway, prepare_video_input, subclip_bounds
from video_event_highlights.features.video_cache import read_video_shard
from video_event_highlights.features.cache import fingerprint
from video_event_highlights.data.protocol import sha256


class VideoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.config=tomllib.loads((cls.root/'configs/video-extractors.toml').read_text())
        cls.threads=torch.get_num_threads(); torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls): torch.set_num_threads(cls.threads)

    def test_native_duration_preserves_eight_second_coverage(self):
        for family in ('x3d_s','slowfast_r50'):
            bounds=subclip_bounds(1000,9000,self.config[family])
            self.assertEqual(bounds[0][0],1000)
            self.assertEqual(bounds[-1][1],9000)
            self.assertEqual(len(bounds),4)
        self.assertEqual(subclip_bounds(0,8000,self.config['x3d_s'])[0],(0,2600))

    def test_pack_pathway_matches_reference_indices(self):
        frames=torch.arange(32).reshape(1,32,1,1).expand(3,-1,2,2)
        slow,fast=pack_pathway(frames)
        self.assertTrue(torch.equal(slow[0,:,0,0],torch.linspace(0,31,8).long()))
        self.assertTrue(torch.equal(fast,frames))

    def test_model_input_shapes_and_normalisation(self):
        for family,count,crop in [('x3d_s',13,182),('slowfast_r50',32,256)]:
            rgb=np.full((count,224,398,3),255,dtype=np.uint8)
            output=prepare_video_input(rgb,self.config,family)
            values=output if isinstance(output,list) else [output]
            self.assertEqual(tuple(values[-1].shape),(3,count,crop,crop))
            self.assertTrue(torch.allclose(values[-1],torch.full_like(values[-1],(.55/.225)),atol=1e-5))

    def test_cache_rejects_other_recipe_and_corruption(self):
        parent=self.root/'.cache/test-video-models'; parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            path=Path(temporary)/'one.pt'
            identity={'subclips':4,'feature_dim':10,'weights':'test','family':'test','recipe':{'test':{'frames':2}}}; window={'target':[1,0,0,0]}
            torch.save({'key':fingerprint(identity),'window':window,'features':torch.ones(4,10),
                        'target':window['target'],'subclips':[{'requested_ms':[1.,2.],'actual_ms':[1.,2.]}]*4},path)
            entry={'sha256':sha256(path),'window':window}
            self.assertEqual(read_video_shard(path,entry,identity)['features'].shape,(4,10))
            with self.assertRaisesRegex(ValueError,'identity'):
                read_video_shard(path,entry,{**identity,'weights':'changed'})
            with path.open('ab') as file: file.write(b'bad')
            with self.assertRaisesRegex(ValueError,'checksum'): read_video_shard(path,entry,identity)
