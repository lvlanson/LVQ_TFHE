### Tutorial (CPU Focussed)

- bash datei anlegen `exp.sh`
```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -w triumphator
#SBATCH -o slurm_logs/exp-%j.out
#SBATCH -J lvq_encrypted
#SBATCH --mem-per-cpu=40G

module switch python/3.9

source env/bin/activate

srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --manhattan
srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --no-manhattan
srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --manhattan
srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --no-manhattan

```

- SBATCH config commands 
    - `--nodes` how many server are used, usually use `1`
    - `--ntasks` how often a command is run
    - `-w` configure which server to use if desired
    - `-o` configure the output sequence of the slurm log file, and possibly location
        - `%j` is job-id
        - `%A` if array is used, gives `JOBID`
        - `%a` if array is used, gives `ARRAYID`
    - `-J` setup job name for the `squeue` (cmd) display
    - `--array=0-3` run jobs simultaneously 
        - `$SLURM_ARRAY_TASK_ID` is available when used and returns the slurm runtime ID of the array
    - `--mem=40G` configures the minimum memory requirement for a node
    - `--mem-per-cpu=40G` configures the minimum memory for the task w.r.t. the array

- bash datei als `sbatch` ausführen
```bash
sbatch exp.sh
```

- watch the jobs in slurm
```
watch -n 0.5 squeue
```

- jobs can be cancelled, assume some job with `JOBID=1450` 
```
scancel 1450
```

- multiple log files can be viewed simultaneously using
```
multitail {logfiles}
```
where logfiles can be either a set of logfiles or adressed via wildcard
```
multitail logfile1 logfile2 logfile3
multitail logfile*
```
which both are equivalent given there are no other logfiles with the pattern `logfile*`


### Working with array

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -w triumphator
#SBATCH -o slurm_logs/exp-%A_%a.out
#SBATCH -J lvq_encrypted
#SBATCH --array=0-3
#SBATCH --mem=40G

module switch python/3.9

source env/bin/activate

declare -a CMD=('srun python3 main.py --seed=44 --data=iris  --bounds=4 --epochs=1 --manhattan'
                'srun python3 main.py --seed=44 --data=iris  --bounds=4 --epochs=1 --no-manhattan'
                'srun python3 main.py --seed=44 --data=wine  --bounds=4 --epochs=1 --manhattan'
                'srun python3 main.py --seed=44 --data=wine  --bounds=4 --epochs=1 --no-manhattan')


${CMD[$SLURM_ARRAY_TASK_ID]}
```
- for the meantime just insert all to be run commands inside some array and invoke them using the `$SLURM_ARRAY_TASK_ID` number