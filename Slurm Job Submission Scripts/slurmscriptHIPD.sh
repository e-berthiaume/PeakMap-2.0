#!/bin/bash
#
#SBATCH --job-name=test1_12_2_HIPD50        # Assign a name to the job
#SBATCH --partition=student-researcher # Which partition to use 
#SBATCH --nodes=1                    # Number of nodes
#SBATCH -t 14-00:00:00               # time limit -t D-HH:MM:SS
#SBATCH --output=test1_12_2HIPD50%j.log    # Output that would print to the screen can be saved here
#SBATCH --error=err_test1_12_2HIPD50%j.log    # Errors that arise will be saved here
#SBATCH --mail-type=ALL                 # Errors that arise will be sent to
#SBATCH --mail-user=eberthiaume@bates.edu # Sent to provided email

pwd; hostname; date

module load anaconda/2025.12-2

conda init

conda activate myhapi

python HITEMP_PD.py

date
