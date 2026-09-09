#!/usr/bin/env python3
"""Prepare the NX latency fix locally; never connect to or start a robot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=root/'debug/g1_localization_latency_20260909/nx_staged')
    args = parser.parse_args()
    sources = [root/'tools/g1_lidar_mapping_docker.sh', root/'tools/g1_lio_latest_input.py',
               root.parent/'navigation_handoff_packages/G1建图导航交接包_20260813/runtime/g1pilot_ros/config/faster_lio_mid360_g1_nx.yaml']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {'state': 'prepared_offline_not_deployed', 'files': []}
    for source in sources:
        target = args.output_dir/source.name
        shutil.copy2(source, target)
        manifest['files'].append({'source': str(source), 'nx_target': '/home/dev/'+source.name,
                                  'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
