"""Regression checks for transient Windows locks without loosening cache integrity."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import resume_sai_goal_confirmation as fix


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary_root=ROOT/'.artifacts/test-confirmation-io';cls.temporary_root.mkdir(parents=True,exist_ok=True)
        fix.runner.torch=torch

    def test_transient_read_lock_retries_but_other_errors_are_not_hidden(self):
        with patch.object(fix.time,'sleep') as sleep:
            operation=unittest.mock.Mock(side_effect=[PermissionError(13,'locked'),PermissionError(13,'locked'),b'ok'])
            self.assertEqual(fix.retry_permission(operation),b'ok');self.assertEqual(sleep.call_count,2)
            for error in (ValueError('corrupt'),FileNotFoundError('missing')):
                operation=unittest.mock.Mock(side_effect=error)
                with self.assertRaises(type(error)):fix.retry_permission(operation)
                self.assertEqual(operation.call_count,1)

    def test_permanent_denial_is_bounded_and_original_error_survives(self):
        error=PermissionError(13,'access denied');operation=unittest.mock.Mock(side_effect=error)
        with patch.object(fix.time,'sleep') as sleep:
            with self.assertRaises(PermissionError) as caught:fix.retry_permission(operation)
        self.assertIs(caught.exception,error);self.assertEqual(operation.call_count,9);self.assertEqual(sleep.call_count,8)

    def test_save_uses_serialized_bytes_and_resume_checks_actual_disk_sha(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve())
            class Guard:
                work=root;cache_cap=2**20
                def check(self):pass
            path=root/'cache/block.pt'
            with fix.patched_io():
                with patch.object(fix.runner,'digest',side_effect=AssertionError('New save must not reopen data file')):
                    fix.save(Guard(),path,{'identity':'id','features':torch.ones(3)})
                value=fix.original.existing(path,'id');self.assertTrue(torch.equal(value['features'],torch.ones(3)))
                with self.assertRaises(ValueError):fix.original.existing(path,'other')
                path.write_bytes(path.read_bytes()+b'corrupt')
                with self.assertRaises(ValueError):fix.original.existing(path,'id')
        self.assertFalse(torch.cuda.is_initialized())

    def test_atomic_replace_retries_and_patches_are_restored(self):
        original_digest=fix.runner.digest
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve());path=root/'file.bin'
            real_replace=Path.replace;calls=[]
            def replace(p,target):
                calls.append(p)
                if len(calls)==1:raise PermissionError(13,'scanner lock')
                return real_replace(p,target)
            with patch.object(Path,'replace',replace),patch.object(fix.time,'sleep'):
                fix.atomic_bytes(path,b'complete')
            self.assertEqual(path.read_bytes(),b'complete');self.assertEqual(len(calls),2)
            with fix.patched_io():self.assertIs(fix.runner.digest,fix.digest)
            self.assertIs(fix.runner.digest,original_digest)

    def test_tensor_loading_retries_actual_open_lock_with_weights_only(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve());path=root/'value.pt'
            fix.runner.atomic_bytes(path,fix.runner.tensor_bytes({'x':torch.tensor([7])}))
            real_read=Path.read_bytes;calls=[]
            def read(p):
                calls.append(p)
                if len(calls)==1:raise PermissionError(13,'temporary lock')
                return real_read(p)
            with patch.object(Path,'read_bytes',read),patch.object(fix.time,'sleep'):
                value=fix.load_tensor(path)
            self.assertEqual(value['x'].tolist(),[7]);self.assertEqual(len(calls),2)


if __name__=='__main__':unittest.main()
