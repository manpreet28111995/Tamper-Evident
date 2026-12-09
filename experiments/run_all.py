import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
env = dict(os.environ)
env["PYTHONPATH"] = ROOT + os.pathsep + HERE + os.pathsep + env.get("PYTHONPATH", "")
for script in ["bench_primitives.py", "bench_bundle.py", "bench_custody.py", "tamper_tests.py", "chain_tamper.py"]:
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, env=env)
