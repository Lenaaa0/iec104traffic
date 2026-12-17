"""Verify and extract an external evaluation-only archive; never train on it.

Obtain the archive linked in reports/evaluation_v3_2026-12-11/external_source.json.
The publisher's MD5 guards completeness; SHA256 is recorded for later identity.
"""
import argparse,hashlib,json
from pathlib import Path


def main():
    import py7zr
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    data=a.archive.read_bytes()
    if hashlib.md5(data).hexdigest()!='6b5747455eeda9bef97a7d1ea76a1185':raise ValueError('Archive does not match publisher checksum')
    a.out.mkdir(parents=True,exist_ok=True)
    with py7zr.SevenZipFile(a.archive) as z:
        targets=[x.filename for x in z.list() if x.filename.endswith('.png') or 'qtester_iec104_only' in x.filename or x.filename.endswith('iecserver1_iec104_only.pcap') or x.filename.endswith('DoS_iecserver1.pcap')]
        for n in targets:
            if Path(n).is_absolute() or '..' in Path(n).parts:raise ValueError('Unsafe archive path')
        z.extract(path=a.out/'extracted',targets=targets)
    (a.out/'selection.json').write_text(json.dumps(dict(selected=targets,source='https://zenodo.org/records/7108614',archive_sha256=hashlib.sha256(data).hexdigest(),
        selection='central HMI and first numbered server IEC104-only captures; fixed topology views, no choice based on scores',
        independent_episode_count=1,warning='two viewpoints of one attack episode, not independent repetitions'),indent=2)+'\n')

if __name__=='__main__':main()
