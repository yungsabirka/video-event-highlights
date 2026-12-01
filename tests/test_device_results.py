"""Result parity, bounded blocks, early publication and validation-before-publish."""

import unittest
import torch
from video_event_highlights.inference.gpu_results import DeviceResults


class DeviceResultsTests(unittest.TestCase):
    def test_interleaved_jobs_and_first_result(self):
        torch.manual_seed(42)
        head=torch.nn.Linear(5,4).eval();schedule=[(i*1000,i*1000+8000) for i in range(6)]
        jobs=sorted((i*1000+j*1800,0,i,j) for i in range(6) for j in range(4))
        vectors=[torch.arange(5,dtype=torch.float32)+i*.1+j*.01 for _,_,i,j in jobs]
        for block_size in (3,32):
            result=DeviceResults(head,schedule,block_size,True)
            first_at=None
            for count,(x,job) in enumerate(zip(vectors,jobs)):
                result.push(x,job)
                if result.rows and first_at is None:first_at=count
                self.assertLessEqual(len(result.features),block_size)
            result.flush()
            self.assertLess(first_at,len(jobs)-1)
            self.assertEqual(len(result.rows),6)
            self.assertFalse(result.partial)
            self.assertTrue(torch.equal(torch.stack(result.embeddings),torch.stack(vectors)))
            with torch.no_grad():
                for i in range(6):
                    ref=head(torch.stack([x for x,job in zip(vectors,jobs) if job[2]==i]).mean(0)).sigmoid()
                    torch.testing.assert_close(torch.tensor(result.rows[i]['scores']),ref)
            self.assertIsNotNone(result.first_publish_perf_counter)

    def test_invalid_block_never_published(self):
        head=torch.nn.Linear(5,4).eval()
        for bad_head in (False,True):
            result=DeviceResults(head,[(0,8000)],32)
            if bad_head:head.bias.data.fill_(float('nan'))
            with self.assertRaises(ValueError):
                for j in range(4):
                    x=torch.ones(5)
                    if not bad_head and j==1:x[0]=float('nan')
                    result.push(x,(0,0,0,j))
            self.assertFalse(result.rows)
        with self.assertRaises(ValueError):DeviceResults(head,[],0)
