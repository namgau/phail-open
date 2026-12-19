#!/usr/bin/env python3
"""a2_lora/robolab_env.py = positronic's RoboLab env.py plus the a2 generated tasks (A2_TASK_META json).

Two textual patches, each asserted to match once, so a changed upstream file fails loudly instead of silently:
benchmark task listing also lists the a2 tasks, and registration loads an a2 task from its own file.
The shared positronic checkout is only read.
"""
import os

P = os.environ['PHAIL_ROOT']
src = open(f'{P}/positronic/positronic/simulator/robolab/env.py').read()

A = "        return tasks\n\n    def tasks(self, spec"
A2 = """        for entry in A2_META:  # generated tasks (not RoboLab's benchmark)
            tasks[entry['task_name']] = {
                'episode_length_s': float(entry['episode_s']),
                'instruction': entry['instruction_variants'] or entry['instruction'],
                'categories': set(),
            }
        return tasks

    def tasks(self, spec"""
B = "auto_register_droid_envs(task=[task], cameras=presets[args.cameras])"
B2 = "auto_register_droid_envs(task=[A2_FILES.get(task, task)], cameras=presets[args.cameras])"
C = "robolab.constants.set_output_dir(tempfile.mkdtemp(prefix='robolab-env-'))\n"
C2 = C + """
# Generated tasks, listed from A2_TASK_META and registered from their own files.
A2_META = json.load(open(os.environ['A2_TASK_META'])) if os.environ.get('A2_TASK_META') else []
A2_FILES = {entry['task_name']: entry['filename'] for entry in A2_META}
"""
for old, new in ((A, A2), (B, B2), (C, C2)):
    assert src.count(old) == 1, f'patch anchor not unique/missing: {old[:60]!r}'
    src = src.replace(old, new)
open(f'{P}/a2_lora/robolab_env.py', 'w').write(src)
print('wrote a2_lora/robolab_env.py')
