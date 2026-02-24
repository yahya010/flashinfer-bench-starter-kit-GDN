"""Pack solution.json without flashinfer-bench dependency."""
import json
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib

config_path = Path("config.toml")
with open(config_path, "rb") as f:
    config = tomllib.load(f)

sol = config["solution"]
build = config["build"]

source_dir = Path(build.get("source_dir", f"solution/{build['language']}"))
files = ["kernel.py"] if build["language"] == "triton" else ["kernel.cu", "kernel.cpp"]

sources = []
for fn in files:
    sources.append({"path": fn, "content": (source_dir / fn).read_text()})

solution = {
    "name": sol["name"],
    "definition": sol["definition"],
    "author": sol["author"],
    "spec": {
        "language": build["language"],
        "target_hardware": ["cuda"],
        "entry_point": build["entry_point"],
        "dependencies": [],
    },
    "sources": sources,
    "description": None,
}

Path("solution.json").write_text(json.dumps(solution, indent=2))
print(f"Packed: {sol['name']} ({build['language']}, {', '.join(files)})")
