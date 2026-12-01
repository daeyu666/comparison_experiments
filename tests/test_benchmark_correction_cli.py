"""Run the Ours-only benchmark orchestration without model dependencies."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("comparison_benchmark_correction",ROOT/"benchmark_paviau.py")
benchmark=importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkCorrectionCLITests(unittest.TestCase):
    def test_only_ours_is_rerun_with_mode_and_other_results_are_kept(self):
        emr=ModuleType("emr_configuration"); emr.validate_hidden_channels=int
        with tempfile.TemporaryDirectory() as directory,patch.dict(sys.modules,{"emr_configuration":emr}):
            root=Path(directory); s2=root/"S2Diff-MH"; s2.mkdir(); (s2/"benchmark_paviau.py").touch()
            old=dict(method="EMR-Diff",dataset="PaviaU",status="ok",weight_source="initialized",
                     seed=1234,input_sha256="same",params_M=1.5)
            benchmark.write_summary(root,[old,dict(method="ours",status="failed")])
            commands=[]
            def run(command,**kw):
                commands.append(command)
                self.assertEqual(Path(command[1]).parent,s2)
                self.assertIn("--no_checkpoints",command)
                self.assertEqual(command[command.index("--diffusion_output")+1],"terminal_correction")
                self.assertLess(command.index("--diffusion_output"),command.index("--ours_args"))
                Path(command[command.index("--_result")+1]).write_text(json.dumps(dict(params_M=20.,diffusion_output="terminal_correction")))
                return SimpleNamespace(returncode=0)
            with patch.object(benchmark,"save_shared_pair",return_value="same"),patch.object(benchmark,"resolve_checkpoint",side_effect=AssertionError("Checked an unselected method")),patch.object(benchmark.subprocess,"run",side_effect=run):
                self.assertEqual(benchmark.main(["--methods","ours","--no_checkpoints","--keep_other_results",
                    "--diffusion_output","terminal_correction","--s2diff_root",str(s2),"--output_dir",str(root)]),0)
            self.assertEqual(len(commands),1)
            with (root/"summary.csv").open(encoding="utf-8-sig",newline="") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([r["method"] for r in rows],["EMR-Diff","ours"])
            self.assertEqual(rows[0]["params_M"],"1.5")
            self.assertEqual(rows[1]["diffusion_output"],"terminal_correction")
            self.assertEqual(rows[1]["status"],"ok")


if __name__=="__main__":
    unittest.main()
