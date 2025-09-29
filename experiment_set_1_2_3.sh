#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -w triumphator
#SBATCH -o slurm_logs/exp-%A_%a.out
#SBATCH -J lvq_encrypted
#SBATCH --array=0-25
#SBATCH --mem-per-cpu=100G
#SBATCH --partition=members

module switch python/3.9

source env/bin/activate

#srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --manhattan
#srun python3 main.py --seed=44 --data="iris"  --bounds=4 --epochs=1 --no-manhattan
#srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --manhattan
#srun python3 main.py --seed=44 --data="wine"  --bounds=4 --epochs=1 --no-manhattan

declare -a CMD=(
                #'srun python3 main.py --seed=44  --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=44  --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                #'srun python3 main.py --seed=54  --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=54  --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                #'srun python3 main.py --seed=64  --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=64  --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                #'srun python3 main.py --seed=154 --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                #'srun python3 main.py --seed=174 --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=174 --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                #'srun python3 main.py --seed=164 --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=154 --data=iris    --bounds=39 --epochs=5 --manhattan'
                #'srun python3 main.py --seed=164 --data=iris    --bounds=11 --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=44  --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=44  --data=wine    --bounds=8  --epochs=5 --no-manhattan'          
                'srun python3 main.py --seed=54  --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=54  --data=wine    --bounds=8  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=64  --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=64  --data=wine    --bounds=8  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=154 --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=154 --data=wine    --bounds=8  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=164 --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=164 --data=wine    --bounds=8  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=174 --data=wine    --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=174 --data=wine    --bounds=8  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=44  --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=44  --data=cancer  --bounds=5  --epochs=5 --no-manhattan'          
                'srun python3 main.py --seed=54  --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=54  --data=cancer  --bounds=5  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=64  --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=64  --data=cancer  --bounds=5  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=154 --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=154 --data=cancer  --bounds=5  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=164 --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=164 --data=cancer  --bounds=5  --epochs=5 --no-manhattan'
                'srun python3 main.py --seed=174 --data=cancer  --bounds=19 --epochs=5 --manhattan'
                'srun python3 main.py --seed=174 --data=cancer  --bounds=5  --epochs=5 --no-manhattan')


${CMD[$SLURM_ARRAY_TASK_ID]}





               
