#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -w triumphator
#SBATCH -o slurm_logs/exp-%A_%a.out
#SBATCH -J lvq_encrypted
#SBATCH --array=0-10
#SBATCH --mem-per-cpu=65G

module switch python/3.9

source env/bin/activate

#srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --manhattan
#srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --no-manhattan
#srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --manhattan
#srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --no-manhattan

declare -a CMD=('srun -u python3 main.py --seed=154 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=154 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=154 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=154 --data=wine --bounds=8 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=164 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=164 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=164 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=164 --data=wine --bounds=8 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=174 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=174 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=174 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=174 --data=wine --bounds=8 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=254 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=254 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=254 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=254 --data=wine --bounds=8 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=264 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=264 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=264 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=264 --data=wine --bounds=8 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=274 --data=iris --bounds=39 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=274 --data=iris --bounds=11 --epochs=5 --no-manhattan'
                'srun -u python3 main.py --seed=274 --data=wine --bounds=19 --epochs=5 --manhattan'
                'srun -u python3 main.py --seed=274 --data=wine --bounds=8 --epochs=5 --no-manhattan')


${CMD[$SLURM_ARRAY_TASK_ID]}
