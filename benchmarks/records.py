import json
import fcntl


def load_records(path):
    with path.open() as source:
        fcntl.flock(source, fcntl.LOCK_SH)
        rows = [json.loads(line) for line in source if line.strip()]
    superseded = {row['supersedes_run_id'] for row in rows if 'supersedes_run_id' in row}
    return [row for row in rows if row['run_id'] not in superseded]
