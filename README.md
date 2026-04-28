# Titanic KNN HPC Project

## Project Architecture

```
HPC_Project/
├── serial/              # Standalone serial implementation
│   └── main.cpp
├── parallel/            # OpenMP or MPI implementation (mandatory)
│   └── main_parallel.cpp
├── bonus/               # GPU implementation: CUDA, ROCm, or OpenCL (optional, +10%)
├── data/                # Dataset and download script
│   ├── train.csv
│   └── download.sh
└── README.md           # Compilation commands and run instructions
```

## Project Description

This project implements a **KNN (K-Nearest Neighbors)** algorithm to predict Titanic passenger survival.

### Pipeline Steps:
1. **CSV Parsing** - Load and parse the Titanic dataset
2. **Data Cleaning** - Handle missing values (imputation)
3. **Normalization** - Min-Max scaling (age between 0 and 1)
4. **KNN Prediction** - Make predictions with K=3 neighbors

## Prerequisites

### Required Dependencies
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install build-essential cmake g++ gfortran git

# For OpenMP (included with GCC)
# For MPI
sudo apt-get install libopenmpi-dev openmpi-bin

# Verify installations
g++ --version
mpicc --version
```

## Compilation

### 1. Download Dataset
```bash
cd data/
bash download.sh      # Downloads the Titanic dataset
cd ..
```

### 2. Compile Serial Version
```bash
cd serial/
g++ -O3 -std=c++11 -o titanic_serial main.cpp
./titanic_serial
```

### 3. Compile Parallel Version (OpenMP/MPI)
```bash
cd parallel/
g++ -O3 -std=c++11 -fopenmp -o titanic_parallel main_parallel.cpp
./titanic_parallel
```

## Running the Application

### Serial Execution
```bash
./serial/titanic_serial
```

### Parallel Execution
```bash
export OMP_NUM_THREADS=4
./parallel/titanic_parallel
```

### With Different Thread Counts
```bash
OMP_NUM_THREADS=1 ./parallel/titanic_parallel
OMP_NUM_THREADS=2 ./parallel/titanic_parallel
OMP_NUM_THREADS=4 ./parallel/titanic_parallel
OMP_NUM_THREADS=8 ./parallel/titanic_parallel
```

## Expected Output

```
Data loaded. Total passengers: 891
Mean age calculated and applied: 29.6965
Min-Max normalization applied (age between 0 and 1)
Launching KNN predictions (K=3)...
AI Accuracy: 67.34%
Computation time: X.XXXXX seconds
Number of OpenMP threads: 4
```

## Performance Analysis

### Speedup Calculation
```
Speedup = Serial_Time / Parallel_Time
```

### Efficiency
```
Efficiency = Speedup / Number_of_Processors
```

## Troubleshooting

### OpenMP not parallelizing
```bash
# Check OpenMP support
g++ -Q --help=warning | grep openmp

# Verify thread count is being used
OMP_NUM_THREADS=1 ./parallel/titanic_parallel
OMP_NUM_THREADS=4 ./parallel/titanic_parallel
```

### Dataset file not found
- Ensure `data/train.csv` exists
- Run `bash data/download.sh` to download it

### Compilation errors
```bash
# Use standard C++11
g++ -O3 -std=c++11 -fopenmp -o titanic_parallel main_parallel.cpp
```

## References

- [OpenMP Documentation](https://www.openmp.org/)
- [Titanic Dataset - Kaggle](https://www.kaggle.com/c/titanic/data)
- [HPC Best Practices](https://hpc.llnl.gov/documentation)

## Author
HPC Project - Parallel KNN Implementation
