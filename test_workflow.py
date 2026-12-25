import json
import sys
import subprocess
import tempfile
import unittest
import csv
from pathlib import Path
from demo import demo
from paired_tre import evaluate
from tre import rigid_matrix


class TestMethods(unittest.TestCase):
    def test_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"demo"
            demo(p)
            rows = evaluate(p)
            self.assertEqual(len(rows),24)
            values = {r[1]:r[-1] for r in rows if r[2]=='patient_mean'}
            self.assertAlmostEqual(values["FHH"],16/3)
            self.assertAlmostEqual(values["T12"],((125**0.5+7)/2+10+2)/3)
            f = p/"transforms.json"
            data = json.loads(f.read_text())
            data["direction"] = "CBCT_to_MRCP"
            f.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                evaluate(p)

    def test_slicer_and_rotation(self):
        from tre import read_markups, compute_tre
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"synthetic.mrk.json"
            mark = dict(coordinateSystem="RAS", coordinateUnits="mm",
                        controlPoints=[dict(positionStatus="defined", label="P1", position=[2,3,4])])
            f.write_text(json.dumps({"markups":[mark]}))
            self.assertEqual(list(read_markups(f, "P1")), [-2,-3,4])
            points = dict(coordinate_system="LPS", units="mm", coordinate_space="original_physical",
                          geometry_verified={"moving":True, "fixed":True},
                          pairs=[dict(id="P1", moving_mm=[2,0,0], fixed_mm=[1,2,0])])
            matrix = [[0,-1,0,1],[1,0,0,0],[0,0,1,0],[0,0,0,1]]
            transforms = dict(coordinate_system="LPS", units="mm", direction="MRCP_to_CBCT",
                              transforms={"FHH":matrix})
            self.assertEqual(compute_tre(points, transforms)["results"][0]["TRE_mm"], 0.0)

    def test_not_rigid(self):
        with self.assertRaises(ValueError):
            rigid_matrix([[2,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])

    def test_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"demo"
            demo(p)
            args = [sys.executable,str(Path(__file__).with_name("respiration.py")),
                    "--video",str(p/"motion.avi"),"--roi","180,120,100,64",
                    "--reference-roi","650,300,100,64","--down-is-caudal"]
            for tag, extra, expected in [("auto",[],30),("manual",["--baseline-frame","5"],5)]:
                out = p/tag
                subprocess.run(args+["--output",str(out)]+extra,check=True)
                with (out/"keyframes.csv").open() as f:
                    ids = [int(r["frame_zero_based"]) for r in csv.DictReader(f)]
                self.assertEqual(ids[0],expected)
                self.assertAlmostEqual(ids[1],15,delta=1)
                self.assertAlmostEqual(ids[2],45,delta=1)
                self.assertEqual(len(list(out.glob("*_*.png"))),4)
            proc = subprocess.run(args+["--output",str(p/"short"),"--stop","20"],capture_output=True)
            self.assertNotEqual(proc.returncode,0)
            self.assertFalse(list((p/"short").glob("candidate*.png")))

if __name__ == "__main__":
    unittest.main()

