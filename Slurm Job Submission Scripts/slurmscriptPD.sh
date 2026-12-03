#!/bin/bash
#
#SBATCH --job-name=9_14_PD        # Assign a name to the job
#SBATCH --partition=student-researcher # Which partition to use 
#SBATCH --nodes=1                    # Number of nodes
#SBATCH -t 14-00:00:00               # time limit -t D-HH:MM:SS
#SBATCH --output=9_14_PD%j.log    # Output that would print to the screen can be saved here
#SBATCH --error=err_9_14_PD%j.log    # Errors that arise will be saved here
#SBATCH --mail-type=ALL                 # Errors that arise will be sent to
#SBATCH --mail-user=eberthiaume@bates.edu # Sent to provided email

pwd; hostname; date

module load anaconda/2025.12-2

conda init

conda activate myhapi

python zcurrent.py

date
