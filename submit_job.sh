#!/bin/bash
#SBATCH --job-name=test_pipeline_rumor_attacks
#SBATCH --partition=students             
#SBATCH --nodes=1                        
#SBATCH --ntasks=1                       
#SBATCH --cpus-per-task=1                
#SBATCH --mem=16G                        
#SBATCH --time=12:00:00                  
#SBATCH --output=risultati_%j.out        
#SBATCH --error=errori_%j.err            

# Load the necessary modules
cd $SLURM_SUBMIT_DIR

# Launch the Python script to run the tests
python3 benchmark.py && python3 graphics.py
