from pathlib import Path
import tempfile
import unittest
from scripts.tools.fix_isaac51_dependencies import patch_lab,PINS


class DependencyProfileTests(unittest.TestCase):
    def test_patch_only_declaration_backup_and_idempotence(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)/'source/isaaclab';directory.mkdir(parents=True)
            path=directory/'setup.py'
            text='dependencies = ["starlette==0.49.1"]\ndef simulate(): return 42\n'
            path.write_text(text)
            _,changed=patch_lab(temp)
            self.assertTrue(changed)
            self.assertEqual(path.read_text(),text.replace('0.49.1','0.45.3'))
            self.assertEqual(path.with_name('setup.py.pre_contrack_isaac51.bak').read_text(),text)
            self.assertFalse(patch_lab(temp)[1])

    def test_refuse_unknown_or_conflicting_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)/'source/isaaclab';directory.mkdir(parents=True)
            path=directory/'setup.py';path.write_text('dependencies=[]')
            with self.assertRaisesRegex(ValueError,'exactly one'):patch_lab(temp)
            path.write_text('dependencies=["starlette==0.49.1"]')
            path.with_name('setup.py.pre_contrack_isaac51.bak').write_text('other original')
            with self.assertRaisesRegex(ValueError,'backup differs'):patch_lab(temp)
            self.assertIn('0.49.1',path.read_text())

    def test_profile_contains_sim_pins_and_no_httpx2(self):
        for pin in ('click==8.1.7','idna==3.10','psutil==5.9.8','packaging==23.0',
                    'starlette==0.45.3','huggingface-hub==0.36.0','ipython==8.37.0'):
            self.assertIn(pin,PINS)
        self.assertNotIn('httpx2',PINS)


if __name__=='__main__':unittest.main()
