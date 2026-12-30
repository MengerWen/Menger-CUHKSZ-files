import os
import subprocess
import time

ps = [20, 60, 80]
# devices = [0, 1, 2]
devices = [3, 4, 5]

processes = []

for p, device in zip(ps, devices):
    process = subprocess.Popen(
        ['python', 'train_gen.py', str(p), str(device)]
    )
    processes.append(process)
    # time.sleep(2.0)

for process in processes:
    process.wait()

print("All tasks completed.")
