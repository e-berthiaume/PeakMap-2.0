#!/bin/bash
#
#SBATCH --job-name=testedg12_2_HI_DG50_        # Assign a name to the job
#SBATCH --partition=student-researcher # Which partition to use 
#SBATCH --nodes=1                    # Number of nodes
#SBATCH -t 14-00:00:00               # time limit -t D-HH:MM:SS
#SBATCH --output=testedg12_2_HI_DG50_%j.log    # Output that would print to the screen can be saved here
#SBATCH --error=err_testedg12_2_HI_DG50_%j.log    # Errors that arise will be saved here
#SBATCH --mail-type=ALL                 # Errors that arise will be sent to
#SBATCH --mail-user=eberthiaume@bates.edu # Sent to provided email

pwd; hostname; date

module load anaconda/2025.12-2

conda init

conda activate myhapi

python test_hitemp_dg.py

date
