#!/bin/bash
#SBATCH --job-name=test_attacks_pipeline
#SBATCH --partition=thesis             
#SBATCH --nodes=1                        
#SBATCH --ntasks=1                       
#SBATCH --cpus-per-task=4                
#SBATCH --mem=16G                        
#SBATCH --time=8:00:00                  
#SBATCH --output=risultati_%j.out        
#SBATCH --error=errori_%j.err            

# Load the necessary modules
cd $SLURM_SUBMIT_DIR

# Launch the Python script to run the tests
python3 benchmark.py && python3 graphics.py
