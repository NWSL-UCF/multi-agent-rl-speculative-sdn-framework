"""Print the main.py command-line arguments stored in a run's args.json."""
import json, re, sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[3] / "code"
VALID = set(re.findall(r"add_argument\('--(\w+)'", (CODE / "main.py").read_text()))
SKIP = {"base_path", "pcap_base_path", "objective"}
FLAGS = {"enable_per_packet_logging", "enable_resource_logging"}

out = []
for key, value in json.loads(Path(sys.argv[1]).read_text()).items():
    if key not in VALID or key in SKIP or value is None:
        continue
    if key in FLAGS:
        if value:
            out.append(f"--{key}")
        continue
    out += [f"--{key}", str(value)]
print(" ".join(out))
